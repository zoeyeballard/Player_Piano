# STAND-IN Zoey final fitting implementation.
"""Fit selected models on the full 80% pool without accessing test rows."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.svm import SVR

from piano.config import ARTIFACT_DIR
from piano.daniel.data import load_clean, load_splits
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order
from piano.zoey.data_access import pool_df
from piano.zoey.piano_net import CNNConfig, load_selected_cnn_config
from piano.zoey.train import fit_cnn


def fit_final(seeds=(0, 1, 2, 3, 4)):
    """Fit RBF, linear, and CNN final models on the full 80% pool."""
    df = load_clean()
    splits = load_splits()
    pool = pool_df(df, splits)

    skill_order = compute_skill_order(pool)
    preprocessor = Preprocessor(skill_order=skill_order).fit(pool)
    features = preprocessor.transform(pool)

    with (ARTIFACT_DIR / "zoey" / "selected_svr.json").open("r", encoding="utf-8") as handle:
        selected_svr = json.load(handle)
    rbf_params = {
        key: selected_svr["best_rbf"][key]
        for key in ("kernel", "C", "epsilon", "gamma")
    }
    linear_params = {
        key: selected_svr["best_linear"][key]
        for key in ("kernel", "C", "epsilon")
    }
    rbf = SVR(**rbf_params).fit(features.X_all, features.y)
    linear = SVR(**linear_params).fit(features.X_all, features.y)

    cfg = load_selected_cnn_config()
    cnn_models = []
    output_dir = ARTIFACT_DIR / "zoey" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    joblib.dump(rbf, output_dir / "svr_rbf.joblib")
    joblib.dump(linear, output_dir / "svr_linear.joblib")
    joblib.dump(skill_order, output_dir / "skill_order.joblib")

    for seed in seeds:
        model, _ = fit_cnn(
            cfg,
            features,
            val_fs=None,
            seed=seed,
            epochs=cfg.epochs,
            device="cpu",
        )
        torch.save(model.state_dict(), output_dir / f"cnn_seed_{seed}.pt")
        cnn_models.append(model)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ARTIFACT_DIR.parents[0],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        commit = "unknown"

    manifest = {
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_fingerprint": splits.fingerprint,
        "selected_svr": selected_svr,
        "selected_cnn": {
            "lr": cfg.lr,
            "epochs": cfg.epochs,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "dense_hidden": list(cfg.dense_hidden),
            "dense_dropout": cfg.dense_dropout,
            "head_hidden": cfg.head_hidden,
            "conv_n_filters": cfg.conv_n_filters,
            "conv_kernel_size": cfg.conv_kernel_size,
            "conv_out_dim": cfg.conv_out_dim,
            "conv_dropout": cfg.conv_dropout,
        },
        "daniel_stand_in": True,
        "hussain_stand_in": True,
        "seeds": list(seeds),
    }
    (output_dir / "config.json").write_text(
        json.dumps(manifest["selected_cnn"], indent=2),
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    fit_final()
