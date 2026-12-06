# STAND-IN Zoey final fitting implementation.
"""Fit selected models on the full 80% pool without accessing test rows."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import torch
from sklearn.svm import SVR

from piano.config import ARTIFACT_DIR
from piano.daniel import STAND_IN as DANIEL_STAND_IN
from piano.daniel.data import load_clean, load_splits
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order
from piano.hussain import (
    ANALYSIS_STAND_IN as HUSSAIN_ANALYSIS_STAND_IN,
    CONV_BRANCH_STAND_IN as HUSSAIN_CONV_BRANCH_STAND_IN,
    EVALUATION_STAND_IN as HUSSAIN_EVALUATION_STAND_IN,
    LEGACY_STAND_IN as HUSSAIN_STAND_IN,
    METRICS_STAND_IN as HUSSAIN_METRICS_STAND_IN,
)
from piano.zoey.data_access import pool_df
from piano.zoey.mlp_net import load_selected_mlp_config
from piano.zoey.piano_net import load_selected_cnn_config
from piano.zoey.train import fit_cnn, fit_mlp


DECISION_RULE_COMMIT = "ddee15e6b35843b34e8b71502679112e5f0a04e5"


def _mlp_config_dict(cfg):
    return {
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "batch_size": cfg.batch_size,
        "epochs": cfg.epochs,
        "hidden": list(cfg.hidden),
        "dropout": cfg.dropout,
    }


def fit_final(seeds=(0, 1, 2, 3, 4)):
    """Fit selected models on the full 80% pool without accessing test rows."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one seed is required")
    torch.set_num_threads(1)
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
    mlp_cfg = load_selected_mlp_config()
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
        mlp_model, _ = fit_mlp(
            mlp_cfg,
            features,
            seed=seed,
            epochs=mlp_cfg.epochs,
            device="cpu",
        )
        torch.save(mlp_model.state_dict(), output_dir / f"mlp_seed_{seed}.pt")
        (output_dir / f"mlp_seed_{seed}_config.json").write_text(
            json.dumps(
                {"seed": seed, "config": _mlp_config_dict(mlp_cfg)},
                indent=2,
            ),
            encoding="utf-8",
        )

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[3],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()

    manifest = {
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_fingerprint": splits.fingerprint,
        "designated_neural": "mlp",
        "decision_rule_commit_hash": DECISION_RULE_COMMIT,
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
        "selected_mlp": _mlp_config_dict(mlp_cfg),
        "daniel_stand_in": bool(DANIEL_STAND_IN),
        "hussain_stand_in": bool(HUSSAIN_STAND_IN),
        "hussain_evaluation_stand_in": bool(HUSSAIN_EVALUATION_STAND_IN),
        "hussain_analysis_stand_in": bool(HUSSAIN_ANALYSIS_STAND_IN),
        "hussain_metrics_stand_in": bool(HUSSAIN_METRICS_STAND_IN),
        "hussain_conv_branch_stand_in": bool(HUSSAIN_CONV_BRANCH_STAND_IN),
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
