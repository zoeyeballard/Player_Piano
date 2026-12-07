"""Verify the saved submission notebooks and independently recompute key results."""

import ast
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import nbformat
import numpy as np
import pandas as pd
import scipy
import scipy.cluster.hierarchy as hierarchy
import scipy.stats as stats
import sklearn
import torch
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks" / "submission"
NOTEBOOKS = [
    "01_data_splits_and_signal_diagnostics.ipynb",
    "02_models_and_cv_tuning.ipynb",
    "03_final_evaluation.ipynb",
]
FIGURES = [
    "skill_correlations.png",
    "target_distribution.png",
    "permutation_baselines.png",
    "cv_rmse_dotplot.png",
    "oof_bootstrap.png",
    "mlp_learning_curve.png",
    "test_rmse_dotplot.png",
    "final_test_bootstrap.png",
    "test_residual_analysis.png",
]
TARGET = "Automation_Probability_2030"
JOB_TITLE = "Job_Title"
RISK = "Risk_Category"
EDUCATION = "Education_Level"
EDUCATION_ORDER = ["High School", "Bachelor's", "Master's", "PhD"]
SKILLS = [f"Skill_{i}" for i in range(1, 11)]
TAB_FEATURES = [
    "Average_Salary",
    "Years_Experience",
    EDUCATION,
    "AI_Exposure_Index",
    "Tech_Growth_Factor",
]
FEATURES = TAB_FEATURES + SKILLS
RISK_ORDER = ["Low", "Medium", "High"]
CHECKS = []


def check(name, passed, detail=""):
    CHECKS.append((name, bool(passed), str(detail)))


def close(actual, expected, tolerance=1e-6):
    return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance)


def report_value(report, notebook, section, key):
    return report[notebook][section][key]["value"]


def clean_data(path):
    frame = pd.read_csv(path)
    frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int64))
    for column in [JOB_TITLE, EDUCATION, RISK]:
        frame[column] = frame[column].astype("string").str.strip().astype(object)
    numeric = [column for column in FEATURES if column != EDUCATION] + [TARGET]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=FEATURES + [TARGET, RISK])
    frame = frame[frame[EDUCATION].isin(EDUCATION_ORDER)]
    frame = frame[frame[RISK].isin(RISK_ORDER)]
    frame = frame[frame[TARGET].between(0, 1)]
    record_columns = [column for column in frame.columns if column != "row_id"]
    frame = frame.sort_values("row_id").drop_duplicates(subset=record_columns, keep="first")
    return frame.reset_index(drop=True)


def fingerprint(test_ids, folds):
    import hashlib

    digest = hashlib.sha256()
    digest.update(b"test:" + ",".join(map(str, np.sort(test_ids))).encode())
    for index, fold in enumerate(folds):
        digest.update(f"|fold{index}:".encode())
        digest.update(",".join(map(str, np.sort(fold["val_idx"]))).encode())
    return digest.hexdigest()[:12]


def make_splits(frame):
    ids = frame["row_id"].to_numpy(dtype=np.int64)
    pool_ids, test_ids = train_test_split(
        ids,
        test_size=0.2,
        stratify=frame[RISK].to_numpy(),
        random_state=42,
    )
    pool_ids, test_ids = np.sort(pool_ids), np.sort(test_ids)
    risk_by_id = frame.set_index("row_id")[RISK]
    pool_risk = risk_by_id.loc[pool_ids].to_numpy()
    folds = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_positions, validation_positions in splitter.split(pool_ids, pool_risk):
        folds.append(
            {
                "train_idx": np.sort(pool_ids[train_positions]),
                "val_idx": np.sort(pool_ids[validation_positions]),
            }
        )
    return pool_ids, test_ids, folds


def skill_order(train_frame):
    correlation = train_frame[SKILLS].astype(np.float64).corr().to_numpy()
    correlation = np.nan_to_num(correlation, nan=0.0)
    distance = 1.0 - np.abs(correlation)
    np.fill_diagonal(distance, 0)
    distance = (distance + distance.T) / 2
    condensed = scipy.spatial.distance.squareform(
        np.clip(distance, 0, None), checks=False
    )
    tree = hierarchy.linkage(condensed, method="average")
    tree = hierarchy.optimal_leaf_ordering(tree, condensed)
    return [SKILLS[index] for index in hierarchy.leaves_list(tree)]


def feature_arrays(frame, train_frame, order):
    education_map = {name: index for index, name in enumerate(EDUCATION_ORDER)}

    def tab_raw(rows):
        columns = []
        for column in TAB_FEATURES:
            if column == EDUCATION:
                values = rows[column].map(education_map)
                if values.isna().any():
                    raise ValueError("Unexpected education category in raw data.")
                columns.append(values.to_numpy(dtype=np.float64))
            else:
                columns.append(rows[column].to_numpy(dtype=np.float64))
        return np.column_stack(columns)

    tab_scaler = StandardScaler().fit(tab_raw(train_frame))
    skill_scaler = StandardScaler().fit(
        train_frame[order].to_numpy(dtype=np.float64)
    )
    tab = tab_scaler.transform(tab_raw(frame))
    skills = skill_scaler.transform(frame[order].to_numpy(dtype=np.float64))
    return np.concatenate([tab, skills], axis=1).astype(np.float32)


def metrics(y_true, prediction):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "r2": float(r2_score(y_true, prediction)),
    }


class IndependentTestGuard:
    def __init__(self, full_frame, test_ids):
        self._full_frame = full_frame
        self._test_ids = np.asarray(test_ids)
        self._unlocked = False

    def unlock(self):
        self._unlocked = True

    def access(self):
        if not self._unlocked:
            raise RuntimeError("Independent test rows are locked before explicit unlock.")
        return (
            self._full_frame[self._full_frame["row_id"].isin(self._test_ids)]
            .sort_values("row_id")
            .reset_index(drop=True)
        )


def independent_recomputations(csv_path):
    frame = clean_data(csv_path)
    pool_ids, test_ids, folds = make_splits(frame)
    pool = frame[frame["row_id"].isin(pool_ids)].sort_values("row_id").reset_index(drop=True)
    test_guard = IndependentTestGuard(frame, test_ids)
    try:
        test_guard.access()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Independent TestGuard did not lock test rows.")
    test_guard.unlock()
    test = test_guard.access()
    order = skill_order(pool)
    x_pool = feature_arrays(pool, pool, order)
    x_test = feature_arrays(test, pool, order)
    y_pool = pool[TARGET].to_numpy(dtype=np.float32)
    y_test = test[TARGET].to_numpy(dtype=np.float32)

    fold_predictions = np.full(len(pool), np.nan, dtype=np.float64)
    pool_position = {row_id: index for index, row_id in enumerate(pool_ids)}
    fold_sizes = []
    for fold in folds:
        train = frame[frame["row_id"].isin(fold["train_idx"])].sort_values("row_id")
        validation = frame[frame["row_id"].isin(fold["val_idx"])].sort_values("row_id")
        fold_sizes.append((len(train), len(validation)))
        fold_mean = float(train[TARGET].mean())
        for row_id, target_value in zip(validation["row_id"], validation[TARGET]):
            fold_predictions[pool_position[int(row_id)]] = fold_mean
    if not np.isfinite(fold_predictions).all():
        raise ValueError("Independent CV baseline did not predict every pool row.")
    cv_baseline = metrics(pool[TARGET].to_numpy(dtype=np.float64), fold_predictions)

    train_mean = float(y_pool.mean())
    baseline_prediction = np.full(len(y_test), train_mean, dtype=np.float32)
    test_baseline = metrics(y_test, baseline_prediction)
    test_sst = float(np.sum((y_test - y_test.mean()) ** 2))
    test_baseline_r2_manual = float(
        1 - np.sum((y_test - baseline_prediction) ** 2) / test_sst
    )
    rbf = SVR(
        kernel="rbf",
        C=0.31622776601683794,
        epsilon=0.0075,
        gamma=0.0001,
    ).fit(x_pool, y_pool)
    prediction = rbf.predict(x_test)
    test_rbf = metrics(y_test, prediction)

    target_pool = pool[TARGET].to_numpy(dtype=np.float64)
    grand_mean = float(target_pool.mean())
    grouped = pool.groupby(JOB_TITLE)[TARGET]
    ss_between = sum(
        len(group) * (float(group.mean()) - grand_mean) ** 2
        for _, group in grouped
    )
    eta_squared = float(ss_between / np.sum((target_pool - grand_mean) ** 2))
    title_anova = stats.f_oneway(
        *(group[TARGET].to_numpy() for _, group in pool.groupby(JOB_TITLE))
    )
    title_summary = pool.groupby(JOB_TITLE)[TARGET].agg(["count", "std"])
    nonconstant = title_summary["std"].notna()
    within_title_sd = float(
        np.sqrt(
            np.average(
                title_summary.loc[nonconstant, "std"] ** 2,
                weights=title_summary.loc[nonconstant, "count"] - 1,
            )
        )
    )
    residuals = y_test - prediction
    test_with_residuals = test.assign(residual=residuals)
    risk_residual_means = test_with_residuals.groupby(RISK)["residual"].mean().to_dict()
    high_threshold = test[TARGET].quantile(0.75)
    high_rows = test[TARGET] >= high_threshold
    high_risk_rmse = float(
        np.sqrt(np.mean((y_test[high_rows.to_numpy()] - prediction[high_rows.to_numpy()]) ** 2))
    )

    maximum_correlations = []
    target_series = pool[TARGET].to_numpy(dtype=np.float64)
    for feature in FEATURES:
        values = pool[feature]
        if feature == EDUCATION:
            values = values.map({name: index for index, name in enumerate(EDUCATION_ORDER)})
        maximum_correlations.append(
            (feature, float(stats.pearsonr(values.to_numpy(dtype=np.float64), target_series).statistic))
        )
    maximum_correlations.sort(key=lambda item: abs(item[1]), reverse=True)

    return {
        "rows": len(frame),
        "pool_rows": len(pool),
        "test_rows": len(test),
        "fingerprint": fingerprint(test_ids, folds),
        "fold_sizes": fold_sizes,
        "feature_count": x_pool.shape[1],
        "feature_names": TAB_FEATURES + order,
        "test_baseline": test_baseline,
        "test_baseline_r2_manual": test_baseline_r2_manual,
        "test_rbf": test_rbf,
        "test_rbf_r2_manual": float(
            1 - np.sum((y_test - prediction) ** 2) / test_sst
        ),
        "cv_baseline": cv_baseline,
        "pool_mean": train_mean,
        "eta_squared": eta_squared,
        "anova_f": float(title_anova.statistic),
        "within_title_sd": within_title_sd,
        "overall_sd": float(pool[TARGET].std(ddof=1)),
        "risk_residual_means": risk_residual_means,
        "high_risk_rmse": high_risk_rmse,
        "prediction_min": float(prediction.min()),
        "prediction_max": float(prediction.max()),
        "prediction_sd": float(prediction.std(ddof=1)),
        "maximum_correlations": maximum_correlations,
        "mean_abs_pearson": float(
            np.abs(pool[SKILLS].corr(method="pearson").to_numpy()[~np.eye(10, dtype=bool)]).mean()
        ),
        "mean_abs_spearman": float(
            np.abs(pool[SKILLS].corr(method="spearman").to_numpy()[~np.eye(10, dtype=bool)]).mean()
        ),
    }


def extract_notebook_text(notebook):
    source_parts = []
    output_parts = []
    code_sources = []
    for cell in notebook.cells:
        source = cell.get("source", "")
        source_parts.append(source)
        if cell.cell_type == "code":
            code_sources.append(source)
            for output in cell.get("outputs", []):
                if output.output_type == "error":
                    output_parts.append(output.get("ename", "") + output.get("evalue", ""))
                for key in ("text",):
                    if key in output:
                        value = output[key]
                        output_parts.append(
                            "".join(value) if isinstance(value, list) else str(value)
                        )
                for mime_type, value in output.get("data", {}).items():
                    if mime_type not in (
                        "text/plain",
                        "text/html",
                        "text/markdown",
                        "application/json",
                    ):
                        continue
                    if isinstance(value, list):
                        output_parts.append("".join(str(part) for part in value))
                    elif isinstance(value, str):
                        output_parts.append(value)
    return "\n".join(source_parts), "\n".join(output_parts), code_sources


def compare_report_numbers(saved, rerun):
    differences = []
    if saved.keys() != rerun.keys():
        return [f"top-level keys differ: {sorted(saved)} vs {sorted(rerun)}"]
    for notebook in saved:
        if saved[notebook].keys() != rerun[notebook].keys():
            differences.append(f"{notebook}: section names differ")
            continue
        for section in saved[notebook]:
            expected_section = saved[notebook][section]
            actual_section = rerun[notebook][section]
            if expected_section.keys() != actual_section.keys():
                differences.append(f"{notebook}.{section}: quantity names differ")
                continue
            for key, expected_record in expected_section.items():
                actual_record = actual_section[key]
                for metadata in ("split_label", "source_cell"):
                    if expected_record.get(metadata) != actual_record.get(metadata):
                        differences.append(f"{notebook}.{section}.{key}: {metadata} differs")
                expected, actual = expected_record["value"], actual_record["value"]
                if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                    tolerance = 1e-5 if "bootstrap[" in key else 1e-6
                    if not close(actual, expected, tolerance):
                        differences.append(
                            f"{notebook}.{section}.{key}: {actual} vs {expected} (tol {tolerance})"
                        )
                elif expected != actual:
                    differences.append(
                        f"{notebook}.{section}.{key}: {actual!r} vs {expected!r}"
                    )
    return differences


def check_reference_values(report):
    checks = []

    def compare(name, actual, expected, tolerance=1e-6):
        checks.append((name, close(actual, expected, tolerance), f"{actual} (expected {expected})"))

    cv = ("notebook_02", "cross_validation")
    test = ("notebook_03", "final_evaluation")
    diag = ("notebook_01", "diagnostics")
    for index, expected in enumerate((0.247621, 0.247385, 0.248449)):
        compare(
            f"Reference CV model RMSE {index}",
            report_value(report, *cv, f"oof_comparison[{index}].rmse"),
            expected,
        )
    expected_metrics = {
        0: (0.247621, 0.209313, -0.000217),
        1: (0.247385, 0.209055, 0.001682),
        2: (0.248449, 0.209350, -0.006920),
    }
    for row_index, values in expected_metrics.items():
        for metric, expected in zip(("rmse", "mae", "r2"), values):
            compare(
                f"Reference CV {row_index} {metric}",
                report_value(report, *cv, f"oof_comparison[{row_index}].{metric}"),
                expected,
            )
    seed_values = (0.247407, 0.247539, 0.247739, 0.247866, 0.247643)
    observed_seeds = []
    for seed, expected in enumerate(seed_values):
        actual = report_value(report, *cv, f"oof_comparison[{seed + 3}].rmse")
        observed_seeds.append(actual)
        compare(f"Reference CV MLP seed {seed} RMSE", actual, expected)
    compare("Reference CV MLP mean RMSE", statistics.mean(observed_seeds), 0.247639)
    compare(
        "Reference CV MLP seed SD",
        statistics.stdev(observed_seeds),
        0.000177,
    )
    for model, rmse_expected, sd_expected, tolerance in (
        ("RBF SVR", 0.247380, 0.001905, 1e-6),
        ("Linear SVR", 0.248438, 0.002649, 1e-6),
        ("MLP", 0.24763, 0.0019, 1e-4),
    ):
        prefix = f"cv_fold_summary.{model}."
        compare(
            f"Reference fold mean RMSE {model}",
            report_value(report, *cv, prefix + "rmse_mean"),
            rmse_expected,
            tolerance,
        )
        compare(
            f"Reference fold SD {model}",
            report_value(report, *cv, prefix + "rmse_fold_sd"),
            sd_expected,
            tolerance,
        )
    compare(
        "Reference CV bootstrap seed 3 diff",
        report_value(report, *cv, "bootstrap[3].diff"),
        -0.000481,
        1e-5,
    )
    seed_test_rmse = [
    report_value(report, *test, f"mlp_seed_metrics[{seed}].rmse")
    for seed in range(5)
    ]
    compare(
    "Reference TEST MLP RMSE standard deviation",
    statistics.stdev(seed_test_rmse),
    0.000121,
    1e-6,
    )
    compare(
        "Reference CV bootstrap seed 3 lower",
        report_value(report, *cv, "bootstrap[3].lo"),
        -0.000809,
        1e-5,
    )
    compare(
        "Reference CV bootstrap seed 3 upper",
        report_value(report, *cv, "bootstrap[3].hi"),
        -0.000136,
        1e-5,
    )
    check(
        "CV bootstrap excludes zero only for seed 3",
        [
            report_value(report, *cv, f"bootstrap[{seed}].excludes_zero")
            for seed in range(5)
        ]
        == [False, False, False, True, False],
        "expected [False, False, False, True, False]",
    )

    test_metrics = {
        0: (0.248824, 0.212698, -0.000058),
        1: (0.249863, 0.213469, -0.008430),
        2: (0.251644, 0.214516, -0.022854),
        3: (0.250095, 0.213841, -0.010300),
    }
    for row_index, values in test_metrics.items():
        for metric, expected in zip(("rmse", "mae", "r2"), values):
            compare(
                f"Reference TEST {row_index} {metric}",
                report_value(report, *test, f"final_test_metrics[{row_index}].{metric}"),
                expected,
            )
    seed_test_diffs = (-0.000369, -0.000193, -0.000302, -0.000244, -0.000050)
    for seed, expected in enumerate(seed_test_diffs):
        compare(
            f"Reference TEST bootstrap seed {seed} diff",
            report_value(report, *test, f"bootstrap[{seed}].diff"),
            expected,
            1e-5,
        )
    check(
        "TEST bootstrap excludes zero for no seeds",
        not any(
            report_value(report, *test, f"bootstrap[{seed}].excludes_zero")
            for seed in range(5)
        ),
        "expected zero intervals excluding zero",
    )
    for field, expected, tolerance in (
        ("prediction_summary.minimum", 0.4702, 1e-4),
        ("prediction_summary.maximum", 0.5392, 1e-4),
        ("prediction_summary.sd", 0.01136, 1e-5),
    ):
        compare(
            f"Reference {field}",
            report_value(report, *test, field),
            expected,
            tolerance,
        )
    compare(
        "Reference mean absolute Pearson skill correlation",
        report_value(report, "notebook_01", "skill_correlations", "mean_abs_pearson"),
        0.017750,
    )
    compare(
        "Reference mean absolute Spearman skill correlation",
        report_value(report, "notebook_01", "skill_correlations", "mean_abs_spearman"),
        0.017818,
    )
    compare(
        "Reference RBF permutation p-value",
        report_value(report, *diag, "permutation.rbf_permutation_p"),
        1 / 51,
    )
    compare(
        "Reference MLP permutation p-value",
        report_value(report, *diag, "permutation.mlp_permutation_p"),
        1 / 11,
    )
    check(
        "Reference permutation counts",
        report_value(report, *diag, "permutation.rbf_permutation_k") == 0
        and report_value(report, *diag, "permutation.rbf_permutation_n") == 50
        and report_value(report, *diag, "permutation.mlp_permutation_k") == 0
        and report_value(report, *diag, "permutation.mlp_permutation_n") == 10,
        "expected RBF 0/50 and MLP 0/10",
    )
    compare(
        "Reference Job_Title eta-squared",
        report_value(report, *diag, "job_title.eta_squared"),
        0.857520,
    )
    compare(
        "Reference Job_Title ANOVA F",
        report_value(report, *diag, "job_title.anova_f"),
        753.898,
        1e-3,
    )
    for index, expected in ((0, -0.015765), (1, -0.019649)):
        compare(
            f"Reference numeric-only flexible CV R-squared {index}",
            report_value(report, *diag, f"flexible_cv[{index}].cv_r2"),
            expected,
        )
    title_references = (
        (0, 0.168567, 0.536291),
        (1, 0.106906, 0.813441),
        (2, 0.103216, 0.826095),
    )
    for index, expected_rmse, expected_r2 in title_references:
        compare(
            f"Reference Job_Title CV RMSE {index}",
            report_value(report, *diag, f"title_inclusive_posthoc_cv[{index}].cv_rmse"),
            expected_rmse,
        )
        compare(
            f"Reference Job_Title CV R-squared {index}",
            report_value(report, *diag, f"title_inclusive_posthoc_cv[{index}].cv_r2"),
            expected_r2,
        )
    for feature, expected in (
        ("Skill_1", 0.045076),
        ("Tech_Growth_Factor", 0.042915),
    ):
        screen = report["notebook_01"]["diagnostics"]
        row_index = next(
            index
            for index in range(15)
            if screen[f"univariate_screen[{index}].feature"]["value"] == feature
        )
        compare(
            f"Reference max feature Pearson correlation {feature}",
            screen[f"univariate_screen[{row_index}].pearson"]["value"],
            expected,
        )
    return checks


def output_text(notebook):
    parts = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            text = output.get("text", "")
            parts.append("".join(text) if isinstance(text, list) else str(text))
            for mime_type, value in output.get("data", {}).items():
                if mime_type not in (
                    "text/plain",
                    "text/html",
                    "text/markdown",
                    "application/json",
                ):
                    continue
                if isinstance(value, list):
                    parts.append("".join(str(item) for item in value))
                elif isinstance(value, str):
                    parts.append(value)
    return "\n".join(parts)


def docx_numbers(docx_path):
    namespace_uri = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    namespace = {"w": namespace_uri}
    with zipfile.ZipFile(docx_path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    body = root.find("w:body", namespace)
    if body is None:
        raise ValueError("The DOCX document body is missing.")
    numbers = []
    table_index = 0
    for element in body:
        if element.tag == f"{{{namespace_uri}}}tbl":
            table_index += 1
            if table_index not in (3, 4, 5):
                continue
        elif element.tag != f"{{{namespace_uri}}}p":
            continue
        text = "".join(node.text or "" for node in element.findall(".//w:t", namespace))
        numbers.extend(
            re.findall(
                r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
                text,
            )
        )
    return numbers


def main():
    notebooks = {}
    source_texts = {}
    output_texts = {}
    code_sources = {}
    notebook_load_ok = True
    for name in NOTEBOOKS:
        path = NOTEBOOK_DIR / name
        try:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
        except (OSError, ValueError, nbformat.ValidationError) as exc:
            notebook_load_ok = False
            check(f"Valid JSON and nbformat: {name}", False, str(exc))
            continue
        notebooks[name] = notebook
        source, outputs, sources = extract_notebook_text(notebook)
        source_texts[name], output_texts[name], code_sources[name] = source, outputs, sources
        check(f"Valid JSON and nbformat: {name}", True, "loaded and validated")

    check("All three notebooks load", len(notebooks) == 3)
    if notebook_load_ok and len(notebooks) == 3:
        for name, notebook in notebooks.items():
            code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            counts = [cell.execution_count for cell in code_cells]
            syntax_errors = []
            for index, cell in enumerate(code_cells):
                try:
                    ast.parse(cell.source)
                except SyntaxError as exc:
                    syntax_errors.append(f"cell {index}: {exc}")
            check(
                f"Sequential execution counts: {name}",
                counts == list(range(1, len(code_cells) + 1)),
                f"counts={counts}",
            )
            check(f"Code-cell syntax: {name}", not syntax_errors, "; ".join(syntax_errors))
            has_errors = any(
                output.output_type == "error"
                for cell in code_cells
                for output in cell.outputs
            )
            check(f"No saved error outputs: {name}", not has_errors)
            missing_expected_outputs = []
            for index, cell in enumerate(code_cells):
                source = cell.source
                expected_output = any(
                    token in source for token in ("display(", "plt.show()", "print(")
                )
                if expected_output and not cell.outputs:
                    missing_expected_outputs.append(index)
            check(
                f"Saved outputs present where expected: {name}",
                not missing_expected_outputs,
                f"code-cell positions without outputs={missing_expected_outputs}",
            )
            check(
                f"Notebook under 25 MB: {name}",
                (NOTEBOOK_DIR / name).stat().st_size < 25 * 1024 * 1024,
                f"{(NOTEBOOK_DIR / name).stat().st_size} bytes",
            )
        all_text = "\n".join(source_texts.values()) + "\n" + "\n".join(output_texts.values())
        absolute_path_matches = re.findall(
            r"(?i)(?:/Users/|[A-Z]:\\|/home/)", all_text
        )
        check("No absolute local paths in sources or outputs", not absolute_path_matches)
        check(
            "No local piano imports",
            not re.search(r"(?m)^\s*(?:from|import)\s+piano(?:\.|\s|$)", all_text),
        )
        check("No CNN or Conv1d text", not re.search(r"cnn|conv1d", all_text, re.I))
        prohibited = re.findall(
            r"scored once|one-shot|exactly once|only once", all_text, re.I
        )
        check("No prohibited one-time scoring wording", not prohibited, str(prohibited))
        check(
            "Required interpretation wording",
            "negligible signal" in all_text.lower()
            and "post hoc, cv-only" in all_text.lower()
            and "never used for model or hyperparameter selection" in all_text.lower()
            and "scored in the main run and re-scored in notebook 03" in all_text.lower()
            and "simulated" in all_text.lower(),
        )

        first_code = next(
            cell.source
            for cell in notebooks[NOTEBOOKS[0]].cells
            if cell.cell_type == "code"
        )
        check(
            "Notebook 01 first code cell seeds and prints versions",
            all(
                token in first_code
                for token in (
                    "random.seed(SEED)",
                    "np.random.seed(SEED)",
                    "torch.manual_seed(SEED)",
                    "torch.cuda.manual_seed_all(SEED)",
                    "Python {sys.version",
                    "NumPy {np.__version__}",
                    "PyTorch {torch.__version__}",
                )
            ),
        )
        notebook01_source = "\n".join(code_sources[NOTEBOOKS[0]])
        check(
            "Job_Title analysis identified as post hoc CV-only",
            "post hoc, CV-only" in notebook01_source
            and "does not replace the registered feature comparison" in notebook01_source,
        )
        check(
            "How-to-run guidance in all notebooks",
            all(
                "How to run" in source_texts[name]
                and "MODE=FAST" in source_texts[name]
                and "MODE=FULL" in source_texts[name]
                and "01, 02, and 03 in that order" in source_texts[name]
                for name in NOTEBOOKS
            ),
        )
        check(
            "FAST runtime estimates",
            "about 2 minutes" in source_texts[NOTEBOOKS[0]]
            and "about 4 minutes" in source_texts[NOTEBOOKS[1]]
            and "about 1.5 minutes" in source_texts[NOTEBOOKS[2]],
        )

        cv_source = "\n".join(code_sources[NOTEBOOKS[1]])
        test_source = "\n".join(code_sources[NOTEBOOKS[2]])
        test_data_symbols = []
        for name in NOTEBOOKS[:2]:
            for index, source in enumerate(code_sources[name]):
                tree = ast.parse(source)
                if any(
                    isinstance(node, ast.Name)
                    and node.id in {"test_rows", "test_guard", "test_features"}
                    for node in ast.walk(tree)
                ):
                    test_data_symbols.append(f"{name} code cell {index}")
        no_test_rows_in_cv = not test_data_symbols
        test_index_model_calls = [
            line
            for name in NOTEBOOKS[:2]
            for line in "\n".join(code_sources[name]).splitlines()
            if re.search(r"\.fit\(|\.transform\(|\bscore\(", line)
            and re.search(r"test_idx|test_ids", line)
        ]
        check(
            "No test-row reads in notebooks 01 and 02",
            no_test_rows_in_cv
            and "rows_by_id(df, splits[\"test_idx\"])" not in cv_source
            and not test_index_model_calls,
            f"test-data symbols={test_data_symbols}; model calls mentioning test indices={test_index_model_calls}",
        )
        check(
            "Training-only standardization and fixed ordinal mapping",
            "StandardScaler().fit(self._tab_raw(train_frame))" in cv_source
            and "StandardScaler().fit(train_frame[self.skill_order]" in cv_source
            and "education_map = {name: index for index, name in enumerate(EDUCATION_ORDER)}"
            in cv_source,
        )
        check(
            "TestGuard precedes final test scoring",
            "class TestGuard" in test_source
            and test_source.index("class TestGuard")
            < test_source.index("UNLOCK_TEST = True")
            < test_source.index("test_rows = test_guard.access()")
            < test_source.index("test_metrics ="),
        )
        check(
            "R-squared implementation uses evaluation-set SST",
            "return float(r2_score(y_true, y_pred))" in test_source
            and "r2_score(y_true, y_pred)" in cv_source,
        )
        check(
            "Seeds and fixed SVR protocol",
            "NEURAL_SEEDS = (0, 1, 2, 3, 4)" in source_texts[NOTEBOOKS[0]]
            and not re.search(r"SVR\([^)]*random_state\s*=", cv_source)
            and "kernel\": \"rbf\", \"C\": 0.31622776601683794" in cv_source,
        )
        check(
            "CV dot-plot requirements",
            "ax.set_xlim(0.2472, 0.2488)" in cv_source
            and "ax.ticklabel_format(axis=\"x\", style=\"plain\", useOffset=False)" in cv_source
            and "ax.set_yticks(NEURAL_SEEDS)" in cv_source
            and "bbox_to_anchor=(0.5, -0.2)" in cv_source
            and "set_yticks(range(5))" in cv_source,
        )
        check(
            "Test dot-plot requirements",
            "ax.set_xlim(0.2484, 0.2520)" in test_source
            and "ax.ticklabel_format(axis=\"x\", style=\"plain\", useOffset=False)" in test_source
            and "ax.set_yticks(NEURAL_SEEDS)" in test_source
            and "bbox_to_anchor=(0.5, -0.2)" in test_source
            and "set_yticks(range(5))" in test_source
            and "ax.axvline(0, color=\"black\"" in test_source,
        )
        figure_title_tags = {
            NOTEBOOKS[0]: (
                "Pearson skill correlations [POOL, diagnostic]",
                "Target distribution [POOL, diagnostic]",
                "RBF-SVR permutation [CV OOF]",
                "MLP permutation [CV OOF]",
            ),
            NOTEBOOKS[1]: (
                "Per-seed CV RMSE [CV OOF]",
                "RBF SVR minus MLP RMSE [CV OOF]",
                "MLP learning curve [CV OOF]",
            ),
            NOTEBOOKS[2]: (
                "Per-seed test RMSE [TEST]",
                "Paired bootstrap: RBF SVR minus MLP [TEST]",
                "Residual vs predicted [TEST]",
                "Residual distribution [TEST]",
                "Residual QQ plot [TEST]",
                "Actual vs predicted [TEST]",
            ),
        }
        figure_sources_ok = all(
            all(title in "\n".join(code_sources[name]) for title in titles)
            and "dpi=300" in "\n".join(code_sources[name])
            and "xlabel" in "\n".join(code_sources[name])
            and "ylabel" in "\n".join(code_sources[name])
            for name, titles in figure_title_tags.items()
        )
        check("Figure titles, axis labels, split tags, and 300 dpi", figure_sources_ok)
        saved_figures_ok = True
        saved_figure_details = []
        for filename in FIGURES:
            path = ROOT / "report_figures" / filename
            if not path.is_file():
                saved_figures_ok = False
                saved_figure_details.append(f"{filename}: missing")
                continue
            with Image.open(path) as image:
                dpi = image.info.get("dpi", (0, 0))
                saved_figure_details.append(f"{filename}: {dpi}")
                if not (
                    math.isclose(dpi[0], 300, abs_tol=1)
                    and math.isclose(dpi[1], 300, abs_tol=1)
                ):
                    saved_figures_ok = False
        check(
            "Repository report figure set and 300 dpi",
            saved_figures_ok,
            "; ".join(saved_figure_details),
        )
        check(
            "Notebook 02 CV baseline and fold summary",
            "display(baseline_fold_table)" in cv_source
            and "display(fold_mean_summary)" in cv_source
            and all(name in cv_source for name in ("RBF SVR", "Linear SVR", "MLP (mean across five seeds)")),
        )
        check(
            "Notebook 03 residual-use notes",
            "Residuals are post-hoc diagnostics only and were not used for model selection."
            in test_source
            and "The table of largest test errors is used for description only; no model or hyperparameter was changed because of it."
            in source_texts[NOTEBOOKS[2]],
        )

    requirements_path = ROOT / "requirements_notebooks.txt"
    expected_pins = {
        "numpy": "2.5.5",
        "pandas": "3.1.1",
        "scikit-learn": "1.9.1",
        "scipy": "1.18.1",
        "torch": "2.15.0",
    }
    requirements = (
        requirements_path.read_text(encoding="utf-8").splitlines()
        if requirements_path.exists()
        else []
    )
    pins = {
        line.split("==", 1)[0].strip().lower(): line.split("==", 1)[1].strip()
        for line in requirements
        if "==" in line and not line.lstrip().startswith("#")
    }
    check(
        "Pinned notebook requirements",
        all(pins.get(package) == version for package, version in expected_pins.items())
        and any("3.12.10" in line for line in requirements),
    )
    check(
        "Recorded tuning CSVs present",
        all(
            (ROOT / "results" / filename).is_file()
            for filename in (
                "svr_cv_results.csv",
                "mlp_lr_cv_results.csv",
                "mlp_arch_cv_results.csv",
                "mlp_wd_cv_results.csv",
            )
        ),
    )
    runtime_versions = (
        sys.version_info[:3] == (3, 12, 10)
        and np.__version__ == "2.5.5"
        and pd.__version__ == "3.1.1"
        and sklearn.__version__ == "1.9.1"
        and scipy.__version__ == "1.18.1"
        and torch.__version__.split("+", 1)[0] == "2.15.0"
    )
    check(
        "Runtime versions match pinned environment",
        runtime_versions,
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, "
        f"scikit-learn {sklearn.__version__}, SciPy {scipy.__version__}, PyTorch {torch.__version__}",
    )

    csv_path = ROOT / "data" / "raw" / "AI_Impact_on_Jobs_2030.csv"
    independent = None
    try:
        independent = independent_recomputations(csv_path)
        check("Raw-data independent recomputations", True, "completed without notebook outputs")
        check(
            "Split sizes, fold structure, and fingerprint",
            independent["rows"] == 3000
            and independent["pool_rows"] == 2400
            and independent["test_rows"] == 600
            and independent["fold_sizes"] == [(1920, 480)] * 5
            and independent["fingerprint"] == "ac599db668cc",
            str(independent["fold_sizes"]),
        )
        check(
            "Registered feature matrix has 15 columns",
            independent["feature_count"] == 15
            and JOB_TITLE not in independent["feature_names"]
            and RISK not in independent["feature_names"],
            str(independent["feature_names"]),
        )
        check(
            "Independent held-out training-mean baseline",
            close(independent["pool_mean"], 0.501125, 1e-6)
            and close(independent["test_baseline"]["rmse"], 0.248824)
            and close(independent["test_baseline"]["mae"], 0.212698)
            and close(independent["test_baseline"]["r2"], -0.000058),
            str(independent["test_baseline"]),
        )
        check(
            "Independent held-out RBF SVR",
            close(independent["test_rbf"]["rmse"], 0.249863)
            and close(independent["test_rbf"]["mae"], 0.213469)
            and close(independent["test_rbf"]["r2"], -0.008430),
            str(independent["test_rbf"]),
        )
        check(
            "Independent five-fold CV baseline",
            close(independent["cv_baseline"]["rmse"], 0.247621)
            and close(independent["cv_baseline"]["mae"], 0.209313)
            and close(independent["cv_baseline"]["r2"], -0.000217),
            str(independent["cv_baseline"]),
        )
        check(
            "Independent Job_Title eta-squared",
            close(independent["eta_squared"], 0.857520),
            str(independent["eta_squared"]),
        )
        check(
            "Independent Job_Title and target dispersion",
            close(independent["anova_f"], 753.898, 1e-3)
            and close(independent["within_title_sd"], 0.093850)
            and close(independent["overall_sd"], 0.247645),
            f"F={independent['anova_f']}, within={independent['within_title_sd']}, "
            f"overall={independent['overall_sd']}",
        )
        check(
            "Independent test residual summaries",
            close(independent["risk_residual_means"]["High"], 0.3319, 1e-4)
            and close(independent["risk_residual_means"]["Low"], -0.3249, 1e-4)
            and close(independent["risk_residual_means"]["Medium"], -0.0044, 1e-4)
            and close(independent["high_risk_rmse"], 0.333353),
            f"risk means={independent['risk_residual_means']}, "
            f"high-risk RMSE={independent['high_risk_rmse']}",
        )
        check(
            "Independent RBF prediction range and spread",
            close(independent["prediction_min"], 0.4702, 1e-4)
            and close(independent["prediction_max"], 0.5392, 1e-4)
            and close(independent["prediction_sd"], 0.01136, 1e-5),
            f"{independent['prediction_min']}..{independent['prediction_max']}, "
            f"SD={independent['prediction_sd']}",
        )
        check(
            "Independent skill-correlation summaries",
            close(independent["mean_abs_pearson"], 0.017750)
            and close(independent["mean_abs_spearman"], 0.017818)
            and close(independent["maximum_correlations"][0][1], 0.045076)
            and independent["maximum_correlations"][0][0] == "Skill_1"
            and close(independent["maximum_correlations"][1][1], 0.042915)
            and independent["maximum_correlations"][1][0] == "Tech_Growth_Factor",
            f"top correlations={independent['maximum_correlations'][:2]}",
        )
        check(
            "R-squared convention uses evaluation-set SST",
            close(
                independent["test_baseline"]["r2"],
                independent["test_baseline_r2_manual"],
            )
            and close(
                independent["test_rbf"]["r2"],
                independent["test_rbf_r2_manual"],
            ),
            "baseline and RBF R-squared use the evaluation set's own SST",
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        check("Raw-data independent recomputations", False, str(exc))

    if len(notebooks) == 3 and independent is not None:
        try:
            with tempfile.TemporaryDirectory(
                prefix="_verify_submission_", dir=NOTEBOOK_DIR
            ) as temporary:
                temporary_root = Path(temporary)
                output_dir = temporary_root / "executed"
                output_dir.mkdir()
                for name in NOTEBOOKS:
                    shutil.copy2(NOTEBOOK_DIR / name, temporary_root / name)
                environment = os.environ.copy()
                environment["MODE"] = "FAST"
                execution_failures = []
                executed_notebooks = {}
                for name in NOTEBOOKS:
                    output_name = Path(name).stem + "_executed.ipynb"
                    command = [
                        sys.executable,
                        "-m",
                        "jupyter",
                        "nbconvert",
                        "--to",
                        "notebook",
                        "--execute",
                        "--ExecutePreprocessor.timeout=1800",
                        "--output",
                        output_name,
                        "--output-dir",
                        str(output_dir),
                        str(temporary_root / name),
                    ]
                    try:
                        result = subprocess.run(
                            command,
                            cwd=temporary_root,
                            env=environment,
                            text=True,
                            capture_output=True,
                            timeout=2400,
                            check=False,
                        )
                    except subprocess.TimeoutExpired as exc:
                        execution_failures.append(f"{name}: timed out: {exc}")
                        break
                    if result.returncode:
                        execution_failures.append(
                            f"{name}: exit {result.returncode}\n"
                            + (result.stderr + result.stdout)[-5000:]
                        )
                        break
                    output_path = output_dir / output_name
                    executed_notebooks[name] = nbformat.read(output_path, as_version=4)
                check(
                    "Clean-copy FAST execution",
                    not execution_failures and len(executed_notebooks) == 3,
                    "; ".join(execution_failures) if execution_failures else "all three completed",
                )
                rerun_report_path = temporary_root / "report_numbers.json"
                if not execution_failures and rerun_report_path.is_file():
                    saved_report = json.loads(
                        (ROOT / "report_numbers.json").read_text(encoding="utf-8")
                    )
                    rerun_report = json.loads(rerun_report_path.read_text(encoding="utf-8"))
                    report_differences = compare_report_numbers(saved_report, rerun_report)
                    check(
                        "Saved and clean-rerun report numbers match",
                        not report_differences,
                        "; ".join(report_differences[:12]) or "all report quantities match",
                    )
                    reference_results = check_reference_values(rerun_report)
                    for name, passed, detail in reference_results:
                        check(name, passed, detail)
                else:
                    check(
                        "Saved and clean-rerun report numbers match",
                        False,
                        "clean run did not produce report_numbers.json",
                    )

                if not execution_failures:
                    generated_figure_dir = temporary_root / "report_figures"
                    generated = True
                    dpi_results = []
                    for filename in FIGURES:
                        image_path = generated_figure_dir / filename
                        if not image_path.is_file():
                            generated = False
                            dpi_results.append(f"{filename}: missing")
                            continue
                        with Image.open(image_path) as image:
                            dpi = image.info.get("dpi", (0, 0))
                            dpi_results.append(f"{filename}: {dpi}")
                            if not (
                                math.isclose(dpi[0], 300, abs_tol=1)
                                and math.isclose(dpi[1], 300, abs_tol=1)
                            ):
                                generated = False
                    check(
                        "All nine report figures generated at 300 dpi",
                        generated,
                        "; ".join(dpi_results),
                    )
                    curve_output = any(
                        output.output_type == "display_data"
                        and "image/png" in output.get("data", {})
                        for cell in executed_notebooks[NOTEBOOKS[1]].cells
                        if cell.cell_type == "code"
                        for output in cell.outputs
                    )
                    check(
                        "FAST MLP learning curve displayed",
                        curve_output,
                    )
        except (OSError, ValueError, nbformat.ValidationError) as exc:
            check("Clean-copy FAST execution", False, str(exc))
    else:
        check("Clean-copy FAST execution", False, "notebooks or independent data checks unavailable")
        check("Saved and clean-rerun report numbers match", False, "execution not available")

    docx_path = ROOT / "Project_Piano_Final_Report.docx"
    if not docx_path.exists():
        check("Optional DOCX report cross-check", True, "report DOCX is absent")
    elif len(notebooks) == 3:
        document_numbers = docx_numbers(docx_path)
        notebook_outputs = "\n".join(output_texts.values())
        missing_numbers = [
            number
            for number in document_numbers
            if number not in notebook_outputs and number.rstrip("0").rstrip(".") not in notebook_outputs
        ]
        check(
            "Optional DOCX report cross-check",
            not missing_numbers,
            f"numbers not found in notebook outputs: {missing_numbers[:30]}",
        )

    print("PASS/FAIL verification table")
    print("| Status | Check | Details |")
    print("|---|---|---|")
    for name, passed, detail in CHECKS:
        status = "PASS" if passed else "FAIL"
        safe_detail = detail.replace("|", "\\|").replace("\n", " ")
        print(f"| {status} | {name} | {safe_detail} |")
    failures = [item for item in CHECKS if not item[1]]
    print(f"\n{len(CHECKS) - len(failures)}/{len(CHECKS)} checks passed.")
    status_table = [
        "| Status | Check | Details |",
        "|---|---|---|",
    ]
    for name, passed, detail in CHECKS:
        status = "PASS" if passed else "FAIL"
        safe_detail = detail.replace("|", "\\|").replace("\n", " ")
        status_table.append(f"| {status} | {name} | {safe_detail} |")
    failure_details = (
        "\n".join(f"- **{name}:** {detail}" for name, passed, detail in failures)
        if failures
        else "None."
    )
    verification_report = [
        "# Submission verification",
        "",
        f"Result: **{'FAIL' if failures else 'PASS'}** "
        f"({len(CHECKS) - len(failures)}/{len(CHECKS)} checks passed).",
        "",
        "## PASS/FAIL checks",
        "",
        *status_table,
        "",
        "## Commands used",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe scripts\\build_submission_notebooks.py",
        ".\\.venv\\Scripts\\python.exe -m py_compile scripts\\build_submission_notebooks.py verify_submission.py",
        "$env:MODE = 'FAST'",
        ".\\.venv\\Scripts\\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\\submission\\01_data_splits_and_signal_diagnostics.ipynb",
        ".\\.venv\\Scripts\\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\\submission\\02_models_and_cv_tuning.ipynb",
        ".\\.venv\\Scripts\\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\\submission\\03_final_evaluation.ipynb",
        ".\\.venv\\Scripts\\python.exe verify_submission.py",
        "git diff --check",
        "```",
        "",
        "## Result changes",
        "",
        "No model settings, split assignments, predictions, or reference metrics were edited. "
        "The clean-copy run is compared against the saved report numbers and the reference table; "
        "see the checks above for exact outcomes.",
        "",
        "## Not verified",
        "",
        "- FULL tuning mode was not executed; FAST is the documented default submission run.",
        f"- {'`Project_Piano_Final_Report.docx` was parsed and checked.' if docx_path.exists() else '`Project_Piano_Final_Report.docx` is absent, so the optional DOCX cross-check was not applicable.'}",
        "",
        "## Outstanding failures",
        "",
        failure_details,
        "",
    ]
    (ROOT / "VERIFICATION.md").write_text(
        "\n".join(verification_report), encoding="utf-8"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
