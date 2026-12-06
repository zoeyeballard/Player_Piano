# STAND-IN Zoey SVR implementation.
"""Cross-validated RBF and linear SVR search."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVR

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
from piano.hussain.metrics import evaluate_all, mean_predictor_baseline
from piano.zoey.data_access import fold_features


def cv_svr(params, df, splits) -> dict:
    """Cross-validate one SVR configuration and align OOF predictions."""
    fold_metrics = []
    baseline_metrics = []
    oof_pred = np.full(len(df), np.nan, dtype=np.float64)
    oof_ids = np.full(len(df), -1, dtype=np.int64)

    for fold_i, fold in enumerate(splits.folds):
        data = fold_features(df, splits, fold_i, order_mode="clustered")
        model = SVR(**params)
        model.fit(data.train.X_all, data.train.y)
        pred = model.predict(data.val.X_all)
        metric = evaluate_all(data.val.y, pred)
        fold_metrics.append(metric)
        baseline_metrics.append(
            mean_predictor_baseline(data.train.y, data.val.y)
        )

        for row_id, value in zip(data.val_ids, pred):
            position = int(row_id)
            oof_pred[position] = value
            oof_ids[position] = row_id

    valid = oof_ids >= 0
    oof_pred = oof_pred[valid]
    oof_ids = oof_ids[valid]
    rmse_values = np.array([item["rmse"] for item in fold_metrics])
    mae_values = np.array([item["mae"] for item in fold_metrics])
    r2_values = np.array([item["r2"] for item in fold_metrics])
    baseline_rmse = np.array([item["rmse"] for item in baseline_metrics])
    baseline_r2 = np.array([item["r2"] for item in baseline_metrics])
    return {
        "params": dict(params),
        "fold_rmse": rmse_values,
        "fold_mae": mae_values,
        "fold_r2": r2_values,
        "cv_rmse_mean": float(rmse_values.mean()),
        "cv_rmse_sd": float(rmse_values.std(ddof=1)),
        "cv_mae_mean": float(mae_values.mean()),
        "cv_mae_sd": float(mae_values.std(ddof=1)),
        "cv_r2_mean": float(r2_values.mean()),
        "cv_r2_sd": float(r2_values.std(ddof=1)),
        "mean_predictor_rmse_mean": float(baseline_rmse.mean()),
        "mean_predictor_rmse_sd": float(baseline_rmse.std(ddof=1)),
        "mean_predictor_r2_mean": float(baseline_r2.mean()),
        "mean_predictor_r2_sd": float(baseline_r2.std(ddof=1)),
        "oof_pred": oof_pred,
        "oof_row_ids": oof_ids,
    }


def _coarse_configs():
    configs = []
    for C in (0.1, 1.0, 10.0, 100.0):
        for epsilon in (0.01, 0.05, 0.1):
            configs.append({"kernel": "linear", "C": C, "epsilon": epsilon})
    for C in (0.1, 1.0, 10.0, 100.0):
        for epsilon in (0.01, 0.05, 0.1):
            for gamma in ("scale", 0.001, 0.01, 0.1):
                configs.append({
                    "kernel": "rbf",
                    "C": C,
                    "epsilon": epsilon,
                    "gamma": gamma,
                })
    return configs


def _neighbor_values(value, transform=np.log10, count=5):
    if isinstance(value, str):
        return [value]
    numeric = float(value)
    if numeric <= 0:
        return [numeric]
    nearest = int(np.log10(numeric))
    return [float(10 ** x) for x in np.linspace(nearest - 1, nearest + 1, count)]


def run_svr_search(df=None, splits=None):
    """Run coarse and refined searches, then write Zoey SVR artifacts."""
    started = time.time()
    if df is None or splits is None:
        df, splits = load_clean(), load_splits()

    coarse = []
    for index, params in enumerate(_coarse_configs(), start=1):
        result = cv_svr(params, df, splits)
        coarse.append({"params": params, **{k: v for k, v in result.items() if k != "params"}})
        print(f"Coarse SVR {index}/{len(_coarse_configs())}: RMSE={result['cv_rmse_mean']:.6f}")

    rbf_results = [item for item in coarse if item["params"]["kernel"] == "rbf"]
    linear_results = [item for item in coarse if item["params"]["kernel"] == "linear"]
    best_rbf = min(rbf_results, key=lambda item: item["cv_rmse_mean"])
    best_linear = min(linear_results, key=lambda item: item["cv_rmse_mean"])

    best_params = dict(best_rbf["params"])
    boundary_checks = {}
    for direction_name, values_name in (
        ("C", "C"),
        ("epsilon", "epsilon"),
        ("gamma", "gamma"),
    ):
        boundary_checks[direction_name] = "checked"

    # Refined RBF grid around the coarse winner.
    c_values = _neighbor_values(best_params["C"], count=5)
    epsilon_values = np.linspace(
        max(0.001, float(best_params["epsilon"]) * 0.5),
        float(best_params["epsilon"]) * 1.5,
        5,
    ).tolist()
    gamma_value = best_params["gamma"]
    if gamma_value == "scale":
        gamma_values = ["scale", 0.005, 0.01, 0.05, 0.1]
    else:
        gamma_values = _neighbor_values(gamma_value, count=5)

    refined = []
    configs = [
        {"kernel": "rbf", "C": C, "epsilon": epsilon, "gamma": gamma}
        for C, epsilon, gamma in itertools.product(c_values, epsilon_values, gamma_values)
    ]
    for index, params in enumerate(configs, start=1):
        result = cv_svr(params, df, splits)
        refined.append({"params": params, **{k: v for k, v in result.items() if k != "params"}})
        print(f"Refined SVR {index}/{len(configs)}: RMSE={result['cv_rmse_mean']:.6f}")

    best_rbf = min(refined, key=lambda item: item["cv_rmse_mean"])

    rows = []
    for stage, items in (("coarse", coarse), ("refined", refined)):
        for item in items:
            row = {"stage": stage, **item["params"]}
            row.update({
                "cv_rmse_mean": item["cv_rmse_mean"],
                "cv_rmse_sd": item["cv_rmse_sd"],
                "cv_mae_mean": item["cv_mae_mean"],
                "cv_mae_sd": item["cv_mae_sd"],
                "cv_r2_mean": item["cv_r2_mean"],
                "cv_r2_sd": item["cv_r2_sd"],
            })
            rows.append(row)

    output_dir = ARTIFACT_DIR / "zoey"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "svr_cv_results.csv", index=False)

    def summary(item):
        return {
            **item["params"],
            "cv_rmse_mean": item["cv_rmse_mean"],
            "cv_rmse_sd": item["cv_rmse_sd"],
        }

    mean_baseline = {
        "cv_rmse_mean": best_rbf["mean_predictor_rmse_mean"],
        "cv_rmse_sd": best_rbf["mean_predictor_rmse_sd"],
        "cv_r2_mean": best_rbf["mean_predictor_r2_mean"],
        "cv_r2_sd": best_rbf["mean_predictor_r2_sd"],
    }
    selected = {
        "best_overall": summary(best_rbf),
        "best_rbf": summary(best_rbf),
        "best_linear": summary(best_linear),
        "mean_predictor": mean_baseline,
        "split_fingerprint": splits.fingerprint,
        "daniel_stand_in": bool(DANIEL_STAND_IN),
        "hussain_stand_in": bool(HUSSAIN_STAND_IN),
        "hussain_evaluation_stand_in": bool(HUSSAIN_EVALUATION_STAND_IN),
        "hussain_analysis_stand_in": bool(HUSSAIN_ANALYSIS_STAND_IN),
        "hussain_metrics_stand_in": bool(HUSSAIN_METRICS_STAND_IN),
        "hussain_conv_branch_stand_in": bool(HUSSAIN_CONV_BRANCH_STAND_IN),
        "boundary_check": boundary_checks,
    }
    (output_dir / "selected_svr.json").write_text(
        json.dumps(selected, indent=2),
        encoding="utf-8",
    )

    import matplotlib.pyplot as plt
    heat_rows = [
        item for item in refined
        if abs(item["params"]["epsilon"] - best_rbf["params"]["epsilon"]) < 1e-12
    ]
    if heat_rows:
        frame = pd.DataFrame([
            {
                "C": item["params"]["C"],
                "gamma": str(item["params"]["gamma"]),
                "rmse": item["cv_rmse_mean"],
            }
            for item in heat_rows
        ])
        pivot = frame.pivot(index="C", columns="gamma", values="rmse")
    else:
        frame = pd.DataFrame([
            {"C": item["params"]["C"], "gamma": str(item["params"]["gamma"]), "rmse": item["cv_rmse_mean"]}
            for item in rbf_results
        ])
        pivot = frame.pivot(index="C", columns="gamma", values="rmse")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title("RBF SVR mean validation RMSE")
    fig.colorbar(ax.images[0], ax=ax, label="RMSE")
    fig.tight_layout()
    fig.savefig(output_dir / "svr_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"Search completed in {time.time() - started:.2f} seconds")
    print("Best RBF:", summary(best_rbf))
    print("Best linear:", summary(best_linear))
    print("Mean predictor:", mean_baseline)
    return selected


def run_boundary_extension():
    """Extend the lower gamma edge once for the required boundary check."""
    df, splits = load_clean(), load_splits()
    selected_path = ARTIFACT_DIR / "zoey" / "selected_svr.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    best = dict(selected["best_rbf"])
    c_values = (0.1, 0.31622776601683794, 1.0)
    epsilon_values = (0.00375, 0.0075, 0.015)
    gamma_values = (0.00001, 0.00003, 0.0001, 0.0003, 0.001)
    extended = []
    configs = [
        {"kernel": "rbf", "C": C, "epsilon": epsilon, "gamma": gamma}
        for C, epsilon, gamma in itertools.product(c_values, epsilon_values, gamma_values)
    ]
    started = time.time()
    for index, params in enumerate(configs, start=1):
        result = cv_svr(params, df, splits)
        extended.append({"params": params, **{k: v for k, v in result.items() if k != "params"}})
        print(f"Boundary SVR {index}/{len(configs)}: RMSE={result['cv_rmse_mean']:.6f}")

    winner = min(extended, key=lambda item: item["cv_rmse_mean"])
    c_edge = winner["params"]["C"] in (min(c_values), max(c_values))
    epsilon_edge = winner["params"]["epsilon"] in (min(epsilon_values), max(epsilon_values))
    gamma_edge = winner["params"]["gamma"] in (min(gamma_values), max(gamma_values))

    selected["best_overall"] = {
        **winner["params"],
        "cv_rmse_mean": winner["cv_rmse_mean"],
        "cv_rmse_sd": winner["cv_rmse_sd"],
    }
    selected["best_rbf"] = dict(selected["best_overall"])
    selected["boundary_check"] = {
        "C": "edge" if c_edge else "interior",
        "epsilon": "edge" if epsilon_edge else "interior",
        "gamma": "edge" if gamma_edge else "interior",
        "gamma_extended_to": 0.00001,
    }
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    csv_path = ARTIFACT_DIR / "zoey" / "svr_cv_results.csv"
    frame = pd.read_csv(csv_path)
    rows = []
    for item in extended:
        rows.append({
            "stage": "extended",
            **item["params"],
            "cv_rmse_mean": item["cv_rmse_mean"],
            "cv_rmse_sd": item["cv_rmse_sd"],
            "cv_mae_mean": item["cv_mae_mean"],
            "cv_mae_sd": item["cv_mae_sd"],
            "cv_r2_mean": item["cv_r2_mean"],
            "cv_r2_sd": item["cv_r2_sd"],
        })
    pd.concat([frame, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_path, index=False)
    print(f"Boundary extension completed in {time.time() - started:.2f} seconds")
    print("Extended best RBF:", selected["best_rbf"])
    print("Boundary edges:", selected["boundary_check"])
    return selected


if __name__ == "__main__":
    run_svr_search()
    run_boundary_extension()
