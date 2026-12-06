# STAND-IN Zoey learning-rate and epoch sweep.
"""Cross-validated learning-rate sweep for the Piano CNN."""

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from piano.config import ARTIFACT_DIR, SEED
from piano.daniel import STAND_IN as DANIEL_STAND_IN
from piano.daniel.data import load_clean, load_splits
from piano.hussain import (
    ANALYSIS_STAND_IN as HUSSAIN_ANALYSIS_STAND_IN,
    CONV_BRANCH_STAND_IN as HUSSAIN_CONV_BRANCH_STAND_IN,
    EVALUATION_STAND_IN as HUSSAIN_EVALUATION_STAND_IN,
    LEGACY_STAND_IN as HUSSAIN_STAND_IN,
    METRICS_STAND_IN as HUSSAIN_METRICS_STAND_IN,
)
from piano.hussain.metrics import mean_predictor_baseline
from piano.zoey.data_access import fold_features
from piano.zoey.cnn_tuning import cv_curves, best_epoch_from_curves
from piano.zoey.piano_net import CNNConfig


def run_lr_sweep():
    started = time.time()
    df, splits = load_clean(), load_splits()
    learning_rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    rows = []
    all_curves = {}

    for lr in learning_rates:
        cfg = CNNConfig(lr=lr, epochs=150)
        curves = cv_curves(
            cfg,
            df,
            splits,
            max_epochs=150,
            seeds=(0, 1),
            order_mode="clustered",
        )
        epoch, rmse = best_epoch_from_curves(curves, smooth=5)
        all_curves[lr] = curves
        rows.append({"lr": lr, "best_epoch": epoch, "smoothed_val_rmse": rmse})
        print(f"LR {lr}: epoch={epoch}, smoothed RMSE={rmse:.6f}")

    table = pd.DataFrame(rows).sort_values("smoothed_val_rmse")
    selected_lr = float(table.iloc[0]["lr"])
    output_dir = ARTIFACT_DIR / "zoey"
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "cnn_lr_cv_results.csv", index=False)

    selected_cfg = CNNConfig(lr=selected_lr, epochs=150)
    selected_curves = all_curves[selected_lr]
    best_epoch, best_rmse = best_epoch_from_curves(selected_curves, smooth=5)

    mean_curve = selected_curves["val_rmse"].mean(axis=(0, 1))
    kernel = np.ones(5, dtype=np.float64) / 5
    padded = np.pad(mean_curve, (2, 2), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    threshold = best_rmse * 1.005
    flat_indices = np.flatnonzero(smoothed <= threshold)
    flat_range = (
        int(flat_indices.min() + 1),
        int(flat_indices.max() + 1),
    )

    baseline_rows = []
    for fold_i in range(len(splits.folds)):
        fold = fold_features(df, splits, fold_i, order_mode="clustered")
        baseline_rows.append(mean_predictor_baseline(fold.train.y, fold.val.y)["rmse"])
    mean_baseline = float(np.mean(baseline_rows))

    fig, ax = plt.subplots(figsize=(9, 6))
    for lr in learning_rates:
        curve = all_curves[lr]["val_rmse"].mean(axis=(0, 1))
        padded_curve = np.pad(curve, (2, 2), mode="edge")
        smooth = np.convolve(padded_curve, np.ones(5) / 5, mode="valid")
        ax.plot(np.arange(1, len(smooth) + 1), smooth, label=f"{lr:g}")
    ax.axhline(mean_baseline, color="black", linestyle="--", label="mean predictor")
    ax.axvline(best_epoch, color="red", linestyle=":", label=f"best epoch {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smoothed validation RMSE")
    ax.set_title("CNN learning-rate cross-validation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "cnn_curves.png", dpi=150)
    plt.close(fig)

    selected = {
        "lr": selected_lr,
        "epochs": best_epoch,
        "weight_decay": selected_cfg.weight_decay,
        "batch_size": selected_cfg.batch_size,
        "dense_hidden": list(selected_cfg.dense_hidden),
        "dense_dropout": selected_cfg.dense_dropout,
        "head_hidden": selected_cfg.head_hidden,
        "conv_n_filters": selected_cfg.conv_n_filters,
        "conv_kernel_size": selected_cfg.conv_kernel_size,
        "conv_out_dim": selected_cfg.conv_out_dim,
        "conv_dropout": selected_cfg.conv_dropout,
        "split_fingerprint": splits.fingerprint,
        "daniel_stand_in": bool(DANIEL_STAND_IN),
        "hussain_stand_in": bool(HUSSAIN_STAND_IN),
        "hussain_evaluation_stand_in": bool(HUSSAIN_EVALUATION_STAND_IN),
        "hussain_analysis_stand_in": bool(HUSSAIN_ANALYSIS_STAND_IN),
        "hussain_metrics_stand_in": bool(HUSSAIN_METRICS_STAND_IN),
        "hussain_conv_branch_stand_in": bool(HUSSAIN_CONV_BRANCH_STAND_IN),
        "seeds": [0, 1],
        "flat_region": [flat_range[0], flat_range[1]],
        "best_smoothed_val_rmse": best_rmse,
    }
    (output_dir / "selected_cnn.json").write_text(
        json.dumps(selected, indent=2),
        encoding="utf-8",
    )
    print(table.to_string(index=False))
    print(f"Selected LR={selected_lr}, epoch={best_epoch}, flat region={flat_range}")
    print(f"Sweep timing={time.time() - started:.2f} seconds")
    return selected, table


if __name__ == "__main__":
    run_lr_sweep()
