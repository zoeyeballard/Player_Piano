# STAND-IN Zoey OOF comparison implementation.
"""Cross-validated OOF comparison for SVR and CNN methods."""

import json
import time

import numpy as np
import pandas as pd

from piano.config import ARTIFACT_DIR, SEED
from piano.daniel import STAND_IN as DANIEL_STAND_IN
from piano.daniel.data import load_clean, load_splits
from piano.daniel.experiments import run_shuffled_control
from piano.hussain import (
    ANALYSIS_STAND_IN as HUSSAIN_ANALYSIS_STAND_IN,
    CONV_BRANCH_STAND_IN as HUSSAIN_CONV_BRANCH_STAND_IN,
    EVALUATION_STAND_IN as HUSSAIN_EVALUATION_STAND_IN,
    METRICS_STAND_IN as HUSSAIN_METRICS_STAND_IN,
)
from piano.hussain.metrics import (
    bootstrap_rmse_diff_ci,
    evaluate_all,
    mean_predictor_baseline,
)
from piano.zoey.data_access import fold_features
from piano.zoey.piano_net import load_selected_cnn_config
from piano.zoey.svr_search import cv_svr
from piano.zoey.train import fit_cnn, predict
from piano.zoey.cnn_tuning import cv_cnn


def _cnn_metrics(cfg, df, splits, seeds, order_mode="clustered", shuffle_seeds=None):
    """Train CNN folds and return metrics plus seed-0 OOF predictions."""
    seed_entries = list(seeds)
    if shuffle_seeds is not None:
        seed_entries = list(shuffle_seeds)

    metric_rows = []
    seed0_oof = np.full(len(df), np.nan, dtype=np.float64)
    seed0_ids = np.full(len(df), -1, dtype=np.int64)

    for seed_index, seed in enumerate(seed_entries):
        shuffle_seed = seed if shuffle_seeds is not None else 0
        for fold_i in range(len(splits.folds)):
            fold = fold_features(
                df,
                splits,
                fold_i,
                order_mode=order_mode,
                shuffle_seed=shuffle_seed,
            )
            model, _ = fit_cnn(
                cfg,
                fold.train,
                fold.val,
                seed=seed,
                epochs=cfg.epochs,
                device="cpu",
            )
            pred = predict(model, fold.val, device="cpu")
            metric_rows.append(evaluate_all(fold.val.y, pred))
            if seed_index == 0:
                for row_id, value in zip(fold.val_ids, pred):
                    position = int(row_id)
                    seed0_oof[position] = value
                    seed0_ids[position] = row_id

    valid = seed0_ids >= 0
    seed0_oof = seed0_oof[valid]
    seed0_ids = seed0_ids[valid]
    frame = pd.DataFrame(metric_rows)
    return {
        "rmse": float(frame["rmse"].mean()),
        "mae": float(frame["mae"].mean()),
        "r2": float(frame["r2"].mean()),
        "rmse_sd": float(frame["rmse"].std(ddof=1)),
        "mae_sd": float(frame["mae"].std(ddof=1)),
        "r2_sd": float(frame["r2"].std(ddof=1)),
        "oof_pred": seed0_oof,
        "oof_row_ids": seed0_ids,
    }


def run_oof_comparison():
    """Generate OOF comparison table, bootstraps, and plain-language summary."""
    started = time.time()
    df, splits = load_clean(), load_splits()
    with (ARTIFACT_DIR / "zoey" / "selected_svr.json").open("r", encoding="utf-8") as handle:
        selected_svr = json.load(handle)
    cfg = load_selected_cnn_config()

    rbf_params = {
        key: selected_svr["best_rbf"][key]
        for key in ("kernel", "C", "epsilon", "gamma")
    }
    linear_params = {
        key: selected_svr["best_linear"][key]
        for key in ("kernel", "C", "epsilon")
    }

    rbf = cv_svr(rbf_params, df, splits)
    linear = cv_svr(linear_params, df, splits)

    baseline_rmse = []
    baseline_mae = []
    baseline_r2 = []
    baseline_oof = np.full(len(df), np.nan, dtype=np.float64)
    baseline_ids = np.full(len(df), -1, dtype=np.int64)
    for fold_i in range(len(splits.folds)):
        fold = fold_features(df, splits, fold_i, order_mode="clustered")
        baseline = mean_predictor_baseline(fold.train.y, fold.val.y)
        baseline_rmse.append(baseline["rmse"])
        baseline_mae.append(baseline["mae"])
        baseline_r2.append(baseline["r2"])
        pred = np.full(len(fold.val.y), float(np.mean(fold.train.y)))
        for row_id, value in zip(fold.val_ids, pred):
            position = int(row_id)
            baseline_oof[position] = value
            baseline_ids[position] = row_id

    cnn_clustered = _cnn_metrics(cfg, df, splits, seeds=(0, 1, 2, 3, 4), order_mode="clustered")
    cnn_natural = _cnn_metrics(cfg, df, splits, seeds=(0, 1, 2, 3, 4), order_mode="natural")
    cnn_shuffled = _cnn_metrics(
        cfg,
        df,
        splits,
        seeds=(0,),
        order_mode="shuffled",
        shuffle_seeds=(0, 1, 2, 3, 4),
    )

    rows = [
        {
            "method": "mean_predictor",
            "rmse": float(np.mean(baseline_rmse)),
            "mae": float(np.mean(baseline_mae)),
            "r2": float(np.mean(baseline_r2)),
            "rmse_sd": float(np.std(baseline_rmse, ddof=1)),
            "mae_sd": float(np.std(baseline_mae, ddof=1)),
            "r2_sd": float(np.std(baseline_r2, ddof=1)),
        },
        {
            "method": "linear_svr",
            "rmse": linear["cv_rmse_mean"],
            "mae": linear["cv_mae_mean"],
            "r2": linear["cv_r2_mean"],
            "rmse_sd": linear["cv_rmse_sd"],
            "mae_sd": linear["cv_mae_sd"],
            "r2_sd": linear["cv_r2_sd"],
        },
        {
            "method": "rbf_svr",
            "rmse": rbf["cv_rmse_mean"],
            "mae": rbf["cv_mae_mean"],
            "r2": rbf["cv_r2_mean"],
            "rmse_sd": rbf["cv_rmse_sd"],
            "mae_sd": rbf["cv_mae_sd"],
            "r2_sd": rbf["cv_r2_sd"],
        },
        {
            "method": "cnn_clustered",
            **{key: cnn_clustered[key] for key in ("rmse", "mae", "r2", "rmse_sd", "mae_sd", "r2_sd")},
        },
        {
            "method": "cnn_natural",
            **{key: cnn_natural[key] for key in ("rmse", "mae", "r2", "rmse_sd", "mae_sd", "r2_sd")},
        },
        {
            "method": "cnn_shuffled",
            **{key: cnn_shuffled[key] for key in ("rmse", "mae", "r2", "rmse_sd", "mae_sd", "r2_sd")},
        },
    ]
    comparison = pd.DataFrame(rows)
    output_dir = ARTIFACT_DIR / "zoey"
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "oof_comparison.csv", index=False)

    def true_by_ids(ids):
        return df.set_index("row_id").loc[np.asarray(ids, dtype=np.int64), "Automation_Probability_2030"].to_numpy(dtype=np.float64)

    rbf_true = true_by_ids(rbf["oof_row_ids"])
    linear_true = true_by_ids(linear["oof_row_ids"])
    cnn_true = true_by_ids(cnn_clustered["oof_row_ids"])
    baseline_true = true_by_ids(baseline_ids[baseline_ids >= 0])

    bootstrap_lines = []
    bootstrap_lines.append(
        "RBF vs CNN-clustered: "
        + json.dumps(bootstrap_rmse_diff_ci(
            cnn_true,
            rbf["oof_pred"],
            cnn_clustered["oof_pred"],
            n_boot=2000,
            seed=SEED,
        ), sort_keys=True)
    )
    bootstrap_lines.append(
        "CNN-clustered vs CNN-shuffled: "
        + json.dumps(bootstrap_rmse_diff_ci(
            cnn_true,
            cnn_clustered["oof_pred"],
            cnn_shuffled["oof_pred"],
            n_boot=2000,
            seed=SEED,
        ), sort_keys=True)
    )
    bootstrap_lines.append(
        "RBF vs linear: "
        + json.dumps(bootstrap_rmse_diff_ci(
            rbf_true,
            rbf["oof_pred"],
            linear["oof_pred"],
            n_boot=2000,
            seed=SEED,
        ), sort_keys=True)
    )

    def train_eval_fn(order):
        return float(cv_cnn(
            cfg,
            df,
            splits,
            seeds=(0,),
            order_mode="clustered",
            skill_order=order,
        ).mean_rmse)

    control = run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED)
    control.to_csv(output_dir / "daniel_shuffled_control.csv", index=False)

    md = [
        "# Zoey OOF Comparison",
        "",
        comparison.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Bootstrap RMSE differences",
        "",
    ]
    md.extend(f"- {line}" for line in bootstrap_lines)
    md.extend([
        "",
        "## Stand-ins",
        "",
        f"- Daniel pipeline: STAND_IN={bool(DANIEL_STAND_IN)}",
        f"- Hussain evaluation: STAND_IN={bool(HUSSAIN_EVALUATION_STAND_IN)}",
        f"- Hussain analysis: STAND_IN={bool(HUSSAIN_ANALYSIS_STAND_IN)}",
        f"- Hussain metrics: STAND_IN={bool(HUSSAIN_METRICS_STAND_IN)}",
        f"- Hussain legacy convolution branch: STAND_IN={bool(HUSSAIN_CONV_BRANCH_STAND_IN)}",
        "",
        "## Daniel shuffled-control integration",
        "",
        control.to_markdown(index=False, floatfmt=".6f"),
        "",
        "The control callback uses one fixed ordering for all folds. Row 4 recomputes clustered skill ordering per fold.",
    ])
    (output_dir / "oof_comparison.md").write_text("\n".join(md), encoding="utf-8")

    best = comparison.sort_values("rmse").iloc[0]
    print(comparison.to_string(index=False))
    print("\n".join(bootstrap_lines))
    print("\n6-to-8-line summary:")
    clustered = comparison.set_index("method").loc["cnn_clustered"]
    shuffled = comparison.set_index("method").loc["cnn_shuffled"]
    print(f"1. Best CV RMSE: {best['method']} at {best['rmse']:.6f}.")
    print("2. OOF results compare mean, linear SVR, RBF SVR, and three CNN ordering modes.")
    print("3. Bootstraps use 2,000 paired resamples and the stated seed-0 CNN prediction.")
    print(f"4. Clustered CNN RMSE={clustered['rmse']:.6f}; shuffled CNN RMSE={shuffled['rmse']:.6f}.")
    print(f"5. Clustered minus shuffled difference={clustered['rmse'] - shuffled['rmse']:.6f}.")
    print("6. Test rows are untouched; only the 80% pool is used.")
    print(f"7. Timing={time.time() - started:.2f} seconds.")
    return comparison


if __name__ == "__main__":
    run_oof_comparison()
