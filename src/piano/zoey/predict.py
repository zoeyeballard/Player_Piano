# STAND-IN Zoey final prediction implementation.
"""Load final models and transform arbitrary cleaned-data rows."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch

from piano.config import ARTIFACT_DIR
from piano.zoey.piano_net import CNNConfig, PianoNet
from piano.zoey.train import predict as predict_torch


@dataclass
class FinalModels:
    preprocessor: object
    skill_order: list
    svr_rbf: object
    svr_linear: object
    cnn_models: list
    cnn_config: CNNConfig


def load_final_models() -> FinalModels:
    """Load persisted preprocessor, SVRs, and CNN states."""
    output_dir = ARTIFACT_DIR / "zoey" / "models"
    preprocessor = joblib.load(output_dir / "preprocessor.joblib")
    skill_order = joblib.load(output_dir / "skill_order.joblib")
    svr_rbf = joblib.load(output_dir / "svr_rbf.joblib")
    svr_linear = joblib.load(output_dir / "svr_linear.joblib")

    config_values = __import__("json").loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    cnn_keys = {
        "lr", "weight_decay", "batch_size", "epochs", "dense_hidden",
        "dense_dropout", "head_hidden", "conv_n_filters", "conv_kernel_size",
        "conv_out_dim", "conv_dropout",
    }
    cfg = CNNConfig(**{
        key: tuple(value) if key == "dense_hidden" else value
        for key, value in config_values.items()
        if key in cnn_keys
    })

    manifest = __import__("json").loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    tab_scaler = getattr(preprocessor, "tab_scaler_", None)
    if tab_scaler is None:
        tab_scaler = getattr(preprocessor, "tab_scaler", None)
    if tab_scaler is None:
        raise AttributeError(
            "The fitted Preprocessor must expose tab_scaler_ or tab_scaler."
        )
    cnn_models = []
    for seed in manifest["seeds"]:
        model = PianoNet(cfg, tab_dim=tab_scaler.n_features_in_)
        model.load_state_dict(torch.load(
            output_dir / f"cnn_seed_{seed}.pt",
            map_location="cpu",
        ))
        model.eval()
        cnn_models.append(model)
    return FinalModels(
        preprocessor=preprocessor,
        skill_order=skill_order,
        svr_rbf=svr_rbf,
        svr_linear=svr_linear,
        cnn_models=cnn_models,
        cnn_config=cfg,
    )


def predict_svr(models, df_rows, kernel="rbf") -> np.ndarray:
    """Predict with a persisted SVR model."""
    features = models.preprocessor.transform(df_rows)
    model = models.svr_rbf if kernel == "rbf" else models.svr_linear
    if kernel not in {"rbf", "linear"}:
        raise ValueError("kernel must be rbf or linear")
    return np.asarray(model.predict(features.X_all), dtype=np.float64)


def predict_cnn(models, df_rows) -> np.ndarray:
    """Return one prediction row per seed for cleaned dataframe rows."""
    features = models.preprocessor.transform(df_rows)
    predictions = [
        predict_torch(model, features, device="cpu")
        for model in models.cnn_models
    ]
    return np.vstack(predictions).astype(np.float64)
