"""Five-seed CV comparison and preregistered MLP/CNN decision."""

import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from piano.config import ARTIFACT_DIR, COLS, SEED
from piano.daniel import STAND_IN as DANIEL_STAND_IN
from piano.daniel.data import load_clean, load_splits, rows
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
from piano.zoey.diagnostics import skill_correlation_summary
from piano.zoey.mlp_net import load_selected_mlp_config, neural_model_parameter_counts
from piano.zoey.piano_net import load_selected_cnn_config
from piano.zoey.svr_search import cv_svr
from piano.zoey.train import fit_cnn, fit_mlp, predict, predict_mlp_model


SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 2000


def _pool_ids(splits):
    return np.asarray(
        sorted({int(row_id) for fold in splits.folds for row_id in fold.val_idx}),
        dtype=np.int64,
    )


def _aligned_true(df, row_ids):
    indexed = df.set_index("row_id")
    return indexed.loc[np.asarray(row_ids, dtype=np.int64), COLS["target"]].to_numpy(
        dtype=np.float64
    )


def _mean_predictor(df, splits, pool_ids):
    prediction = np.full(len(pool_ids), np.nan, dtype=np.float64)
    fold_metrics = []
    for fold_i, split in enumerate(splits.folds):
        fold = fold_features(df, splits, fold_i, order_mode="clustered")
        values = np.full(len(fold.val_ids), float(np.mean(fold.train.y)))
        fold_metrics.append(evaluate_all(fold.val.y, values))
        positions = np.searchsorted(pool_ids, fold.val_ids)
        prediction[positions] = values
    if not np.isfinite(prediction).all():
        raise RuntimeError("Mean-predictor OOF predictions did not cover the pool")
    return prediction, fold_metrics


def _neural_cv(name, cfg, df, splits, pool_ids, seeds, order_mode):
    cache_path = ARTIFACT_DIR / "zoey" / f".neural_cv_cache_{name}_{order_mode}.npz"
    signature = json.dumps({
        "config": asdict(cfg),
        "seeds": list(seeds),
        "order_mode": order_mode,
        "fingerprint": splits.fingerprint,
    }, sort_keys=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["signature"].item()) == signature:
                print(f"Reusing cached {name} {order_mode} CV fits.", flush=True)
                return {
                    "predictions": cache["predictions"],
                    "fold_metrics": cache["fold_metrics"],
                    "seed_mean_fold_rmse": cache["seed_mean_fold_rmse"],
                    "mean_fit_seconds": float(cache["mean_fit_seconds"]),
                }
    predictions = np.full((len(seeds), len(pool_ids)), np.nan, dtype=np.float64)
    fold_metrics = np.empty((len(seeds), len(splits.folds), 3), dtype=np.float64)
    fit_seconds = []
    for seed_i, seed in enumerate(seeds):
        for fold_i in range(len(splits.folds)):
            fold = fold_features(df, splits, fold_i, order_mode=order_mode)
            started = time.perf_counter()
            if name == "MLP":
                model, _ = fit_mlp(
                    cfg, fold.train, fold.val, seed=seed, epochs=cfg.epochs,
                    device="cpu",
                )
                values = predict_mlp_model(model, fold.val, device="cpu")
            else:
                model, _ = fit_cnn(
                    cfg, fold.train, fold.val, seed=seed, epochs=cfg.epochs,
                    device="cpu",
                )
                values = predict(model, fold.val, device="cpu")
            fit_seconds.append(time.perf_counter() - started)
            fold_metrics[seed_i, fold_i] = tuple(evaluate_all(fold.val.y, values).values())
            positions = np.searchsorted(pool_ids, fold.val_ids)
            predictions[seed_i, positions] = values
            print(
                f"{name} {order_mode}: seed={seed}, fold={fold_i + 1}/"
                f"{len(splits.folds)} complete",
                flush=True,
            )
    if not np.isfinite(predictions).all():
        raise RuntimeError(f"{name} OOF predictions did not cover every pool row")
    seed_fold_rmse = fold_metrics[:, :, 0]
    result = {
        "predictions": predictions,
        "fold_metrics": fold_metrics,
        "seed_mean_fold_rmse": seed_fold_rmse.mean(axis=1),
        "mean_fit_seconds": float(np.mean(fit_seconds)),
    }
    np.savez_compressed(cache_path, signature=signature, **result)
    return result


def _shuffled_cnn_cv(cfg, df, splits, pool_ids):
    cache_path = ARTIFACT_DIR / "zoey" / ".neural_cv_cache_cnn_shuffled.npz"
    signature = json.dumps({
        "config": asdict(cfg),
        "shuffle_seeds": list(SEEDS),
        "training_seed": 0,
        "order_mode": "shuffled",
        "fingerprint": splits.fingerprint,
    }, sort_keys=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["signature"].item()) == signature:
                print("Reusing cached CNN shuffled CV fits.", flush=True)
                return {
                    "predictions": cache["predictions"],
                    "fold_metrics": cache["fold_metrics"],
                    "seed_mean_fold_rmse": cache["seed_mean_fold_rmse"],
                    "mean_fit_seconds": float(cache["mean_fit_seconds"]),
                }
    predictions = np.full((len(SEEDS), len(pool_ids)), np.nan, dtype=np.float64)
    fold_metrics = np.empty((len(SEEDS), len(splits.folds), 3), dtype=np.float64)
    fit_seconds = []
    for shuffle_i, shuffle_seed in enumerate(SEEDS):
        for fold_i in range(len(splits.folds)):
            fold = fold_features(
                df, splits, fold_i, order_mode="shuffled",
                shuffle_seed=shuffle_seed,
            )
            started = time.perf_counter()
            model, _ = fit_cnn(
                cfg, fold.train, fold.val, seed=0, epochs=cfg.epochs,
                device="cpu",
            )
            values = predict(model, fold.val, device="cpu")
            fit_seconds.append(time.perf_counter() - started)
            fold_metrics[shuffle_i, fold_i] = tuple(evaluate_all(fold.val.y, values).values())
            positions = np.searchsorted(pool_ids, fold.val_ids)
            predictions[shuffle_i, positions] = values
            print(
                f"CNN shuffled: order={shuffle_seed}, fold={fold_i + 1}/"
                f"{len(splits.folds)} complete",
                flush=True,
            )
    if not np.isfinite(predictions).all():
        raise RuntimeError("Shuffled CNN OOF predictions did not cover the pool")
    result = {
        "predictions": predictions,
        "fold_metrics": fold_metrics,
        "seed_mean_fold_rmse": fold_metrics[:, :, 0].mean(axis=1),
        "mean_fit_seconds": float(np.mean(fit_seconds)),
    }
    np.savez_compressed(cache_path, signature=signature, **result)
    return result


def _cv_table_row(
    name, fold_metrics, parameter_count, fit_seconds, replicate_metrics=None
):
    fold_metrics = np.asarray(fold_metrics, dtype=np.float64)
    fold_averages = (
        fold_metrics.mean(axis=0) if fold_metrics.ndim == 3 else fold_metrics
    )
    row = {
        "model": name,
        "rmse_mean": float(fold_averages[:, 0].mean()),
        "rmse_sd_folds": float(fold_averages[:, 0].std(ddof=1)),
        "mae_mean": float(fold_averages[:, 1].mean()),
        "mae_sd_folds": float(fold_averages[:, 1].std(ddof=1)),
        "r2_mean": float(fold_averages[:, 2].mean()),
        "r2_sd_folds": float(fold_averages[:, 2].std(ddof=1)),
        "parameter_count": parameter_count,
        "mean_training_seconds_per_fit": fit_seconds,
    }
    if replicate_metrics is not None:
        replicate_metrics = np.asarray(replicate_metrics, dtype=np.float64)
        if replicate_metrics.ndim == 1:
            replicate_metrics = replicate_metrics[:, None]
        for metric_i, metric in enumerate(("rmse", "mae", "r2")):
            values = replicate_metrics[:, metric_i]
            row[f"seed_{metric}_mean"] = float(values.mean())
            row[f"seed_{metric}_sd"] = float(values.std(ddof=1))
    else:
        for metric in ("rmse", "mae", "r2"):
            row[f"seed_{metric}_mean"] = np.nan
            row[f"seed_{metric}_sd"] = np.nan
    row["n_replicates"] = (
        len(replicate_metrics) if replicate_metrics is not None else 0
    )
    return row


def _paired_bootstrap_lines(y_true, cnn, mlp, rbf):
    rows = []
    mlp_favors = 0
    cnn_favors = 0
    for seed_i, seed in enumerate(SEEDS):
        cnn_mlp = bootstrap_rmse_diff_ci(
            y_true, cnn[seed_i], mlp[seed_i], n_boot=N_BOOT, seed=SEED + seed,
        )
        mlp_rbf = bootstrap_rmse_diff_ci(
            y_true, mlp[seed_i], rbf, n_boot=N_BOOT, seed=SEED + seed,
        )
        cnn_rbf = bootstrap_rmse_diff_ci(
            y_true, cnn[seed_i], rbf, n_boot=N_BOOT, seed=SEED + seed,
        )
        favors_mlp = cnn_mlp["lo"] > 0
        favors_cnn = cnn_mlp["hi"] < 0
        mlp_favors += int(favors_mlp)
        cnn_favors += int(favors_cnn)
        for pair, result in (
            ("CNN - MLP (positive favors MLP)", cnn_mlp),
            ("MLP - RBF SVR (positive favors RBF)", mlp_rbf),
            ("CNN - RBF SVR (positive favors RBF)", cnn_rbf),
        ):
            rows.append({
                "seed": seed,
                "comparison": pair,
                **result,
                "ci_excludes_zero_in_mlp_favor": (
                    bool(favors_mlp) if pair.startswith("CNN - MLP") else None
                ),
                "ci_excludes_zero_in_cnn_favor": (
                    bool(favors_cnn) if pair.startswith("CNN - MLP") else None
                ),
            })
    return rows, mlp_favors, cnn_favors


def run_neural_comparison():
    started = time.perf_counter()
    torch.set_num_threads(1)
    df, splits = load_clean(), load_splits()
    pool_ids = _pool_ids(splits)
    y_true = _aligned_true(df, pool_ids)
    output_dir = ARTIFACT_DIR / "zoey"
    output_dir.mkdir(parents=True, exist_ok=True)

    cnn_cfg = load_selected_cnn_config()
    mlp_cfg = load_selected_mlp_config()
    cnn = _neural_cv("CNN", cnn_cfg, df, splits, pool_ids, SEEDS, "clustered")
    mlp = _neural_cv("MLP", mlp_cfg, df, splits, pool_ids, SEEDS, "natural")

    # Phase 3 changed the selected CNN configuration; regenerate both controls.
    cnn_natural = _neural_cv(
        "CNN", cnn_cfg, df, splits, pool_ids, SEEDS, "natural"
    )
    cnn_shuffled = _shuffled_cnn_cv(cnn_cfg, df, splits, pool_ids)

    svr_data = json.loads((output_dir / "selected_svr.json").read_text(encoding="utf-8"))
    rbf_params = {
        key: svr_data["best_rbf"][key]
        for key in ("kernel", "C", "epsilon", "gamma")
    }
    linear_params = {
        key: svr_data["best_linear"][key]
        for key in ("kernel", "C", "epsilon")
    }
    svr_results = {}
    for name, params in (("rbf_svr", rbf_params), ("linear_svr", linear_params)):
        fit_start = time.perf_counter()
        result = cv_svr(params, df, splits)
        fit_seconds = (time.perf_counter() - fit_start) / len(splits.folds)
        svr_results[name] = (result, fit_seconds)
    rbf_result, rbf_fit_seconds = svr_results["rbf_svr"]
    rbf_map = dict(zip(rbf_result["oof_row_ids"], rbf_result["oof_pred"]))
    rbf_prediction = np.asarray([rbf_map[int(row_id)] for row_id in pool_ids])

    baseline_prediction, baseline_fold_metrics = _mean_predictor(df, splits, pool_ids)
    cnn_counts = neural_model_parameter_counts(cnn_cfg, mlp_cfg)
    cnn_count = cnn_counts["cnn"]
    mlp_count = cnn_counts["mlp"]

    rows = []
    for name, result, parameter_count in (
        ("cnn_clustered", cnn, cnn_count),
        ("cnn_natural", cnn_natural, cnn_count),
        ("cnn_shuffled", cnn_shuffled, cnn_count),
        ("mlp", mlp, mlp_count),
    ):
        rows.append(_cv_table_row(
            name, result["fold_metrics"], parameter_count,
            result["mean_fit_seconds"],
            result["fold_metrics"].mean(axis=1),
        ))

    for name, (result, fit_seconds) in svr_results.items():
        metrics = np.column_stack((
            result["fold_rmse"], result["fold_mae"], result["fold_r2"],
        ))
        rows.append(_cv_table_row(name, metrics, "non-parametric", fit_seconds))
    rows.append(_cv_table_row(
        "mean_predictor", np.asarray([
            (metric["rmse"], metric["mae"], metric["r2"])
            for metric in baseline_fold_metrics
        ]), 0, 0.0,
    ))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "neural_comparison.csv", index=False)
    bootstrap_rows, k_mlp, k_cnn = _paired_bootstrap_lines(
        y_true, cnn["predictions"], mlp["predictions"], rbf_prediction,
    )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    bootstrap_frame.to_csv(output_dir / "neural_bootstrap.csv", index=False)

    d = float(mlp["seed_mean_fold_rmse"].mean() - cnn["seed_mean_fold_rmse"].mean())
    s = float(max(
        mlp["seed_mean_fold_rmse"].std(ddof=1),
        cnn["seed_mean_fold_rmse"].std(ddof=1),
    ))
    skill_train = rows_for_skill_diagnostic(df, splits)
    skill_corr = skill_correlation_summary(skill_train)
    clustered_rmse = float(cnn["seed_mean_fold_rmse"].mean())
    shuffled_rmse = float(cnn_shuffled["seed_mean_fold_rmse"].mean())
    ordering_weak = (
        clustered_rmse >= shuffled_rmse - s
        or max(skill_corr.values()) < 0.1
    )
    tie = abs(d) <= s
    if d < -s and k_mlp >= 3:
        path = "A"
        clause = "Clear MLP win: d < -s and k >= 3."
    elif d > s and k_cnn >= 3:
        path = "B"
        clause = "Clear CNN win: d > s and k' >= 3."
    elif ordering_weak:
        path = "A"
        clause = (
            f"{'Statistical tie' if tie else 'Mixed/unclear result treated as a tie'} "
            "(|d| <= s after applying the mixed-result clause) and weak "
            "clustered-order evidence (clustered CNN is not better than "
            "shuffled CNN by more than s, or mean absolute skill correlation "
            "is below 0.1)."
        )
    else:
        path = "B"
        clause = (
            f"{'Statistical tie' if tie else 'Mixed/unclear result treated as a tie'} "
            "and clustered-order evidence is not weak under the preregistered "
            "tie clause."
        )

    neural_rbf = bootstrap_frame[
        bootstrap_frame["comparison"].isin([
            "MLP - RBF SVR (positive favors RBF)",
            "CNN - RBF SVR (positive favors RBF)",
        ])
    ]
    neural_beats_svr = bool((neural_rbf["hi"] < 0).any())
    standin_banner = (
        f"Stand-ins: Daniel={bool(DANIEL_STAND_IN)}; "
        f"Hussain evaluation={bool(HUSSAIN_EVALUATION_STAND_IN)}, "
        f"analysis={bool(HUSSAIN_ANALYSIS_STAND_IN)}, "
        f"metrics={bool(HUSSAIN_METRICS_STAND_IN)}, "
        f"legacy conv={bool(HUSSAIN_CONV_BRANCH_STAND_IN)}."
    )
    boot_lines = []
    for row in bootstrap_rows:
        boot_lines.append(
            f"- Seed {row['seed']}, {row['comparison']}: "
            f"diff={row['diff']:.6f}, 95% CI [{row['lo']:.6f}, {row['hi']:.6f}]."
        )

    comparison_md = [
        "# Neural model CV comparison",
        "",
        f"> {standin_banner} CV-only; split fingerprint `{splits.fingerprint}`; "
        f"five matched seeds `{SEEDS}`; test set untouched.",
        "",
        comparison.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Paired OOF bootstrap RMSE differences",
        "",
        *boot_lines,
        "",
        f"Paired CNN-versus-MLP bootstrap counts: `k={k_mlp}` in MLP's favor; "
        f"`k'={k_cnn}` in CNN's favor.",
        "",
        f"Mean CNN natural-order RMSE: {cnn_natural['seed_mean_fold_rmse'].mean():.6f}. "
        f"Mean CNN shuffled-order RMSE: {shuffled_rmse:.6f}.",
        "",
        "CNN natural-order replicates use five training seeds; shuffled-order "
        "replicates use five shuffle orders with training seed 0. Both controls "
        "were recomputed because the selected CNN configuration changed in Phase 3.",
    ]
    (output_dir / "neural_comparison.md").write_text(
        "\n".join(comparison_md) + "\n", encoding="utf-8"
    )

    outcome_lines = [
        "# Preregistered neural-model decision",
        "",
        f"**Path {path}: {('MLP' if path == 'A' else 'CNN')} is designated.**",
        "",
        f"Decision rule commit: `ddee15e6b35843b34e8b71502679112e5f0a04e5`.",
        f"Decision clause: {clause}",
        "",
        "## Rule quantities",
        "",
        f"- `d = mean MLP CV RMSE - mean CNN CV RMSE = {d:.8f}`.",
        f"- `s = max(seed SDs) = {s:.8f}`.",
        f"- MLP seed-to-seed CV RMSE mean/SD: "
        f"{mlp['seed_mean_fold_rmse'].mean():.8f} / "
        f"{mlp['seed_mean_fold_rmse'].std(ddof=1):.8f}.",
        f"- CNN seed-to-seed CV RMSE mean/SD: "
        f"{cnn['seed_mean_fold_rmse'].mean():.8f} / "
        f"{cnn['seed_mean_fold_rmse'].std(ddof=1):.8f}.",
        f"- `k={k_mlp}`; `k'={k_cnn}` from per-seed paired 95% bootstrap CIs.",
        f"- Clustered CNN RMSE: {clustered_rmse:.8f}; shuffled CNN RMSE: "
        f"{shuffled_rmse:.8f}; clustered-order advantage: "
        f"{shuffled_rmse - clustered_rmse:.8f}; threshold `s={s:.8f}`.",
        f"- Mean absolute skill correlation: Pearson {skill_corr['pearson']:.8f}; "
        f"Spearman {skill_corr['spearman']:.8f}; cutoff 0.1.",
        "",
        "## What this means",
        "",
        f"- The preregistered rule selects Path {path} for the neural-model designation.",
        "- Mean CV RMSEs are closely spaced; these results are descriptive CV evidence.",
        f"- Neither neural method meaningfully beats RBF SVR by paired bootstrap: "
        f"{'at least one CI excludes zero in neural-model favor' if neural_beats_svr else 'no per-seed CI excludes zero in neural-model favor'}.",
        "- The data are simulated; no test-set rows were read.",
        "",
        "## Reproducibility and budget",
        "",
        f"- Five seeds per clustered CNN and MLP; five CNN shuffle orders "
        f"(one training seed each).",
        f"- Mean fit time: CNN {cnn['mean_fit_seconds']:.2f}s; "
        f"MLP {mlp['mean_fit_seconds']:.2f}s.",
        f"- This phase took {(time.perf_counter() - started) / 60:.2f} minutes.",
        "",
        "## Stand-ins",
        "",
        f"- {standin_banner}",
        "",
        "No override has been applied.",
    ]
    (output_dir / "decision_outcome.md").write_text(
        "\n".join(outcome_lines) + "\n", encoding="utf-8"
    )

    print(comparison.to_string(index=False))
    print(f"\nDecision quantities: d={d:.8f}, s={s:.8f}, k={k_mlp}, k'={k_cnn}")
    print(f"Decision: Path {path}; {clause}")
    print("Paired bootstrap results:")
    print(bootstrap_frame.to_string(index=False))
    print(f"Phase 4 runtime: {(time.perf_counter() - started) / 60:.2f} minutes")
    return comparison


def rows_for_skill_diagnostic(df, splits):
    return rows(df, splits.folds[0].train_idx)


def main():
    run_neural_comparison()


if __name__ == "__main__":
    main()
