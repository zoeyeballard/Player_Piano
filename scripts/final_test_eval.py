
import argparse
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from piano import daniel, hussain
from piano.test_guard import load_test_once
from piano.config import COLS, ARTIFACT_DIR, SEED

from piano.hussain.metrics import (
    evaluate_all,
    mean_predictor_baseline,
    bootstrap_rmse_diff_ci
)

from piano.hussain.analysis import (
    residual_table,
    error_by_risk,
    high_risk_rmse,
    systematic_error,
    heteroscedasticity_check,
    worst_predictions,
    plot_predictions,
    plot_residuals,
    plot_residuals_histogram,
    plot_qq
)

from piano.zoey.data_access import load_all, pool_df
from piano.zoey.predict import (
    load_final_models,
    predict_cnn,
    predict_mlp,
    predict_svr,
)


# Require an explicit evaluation mode
def parse_args():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--confirm-final", action="store_true")

    return parser.parse_args()


# Select rehearsal rows from the training pool
def load_rehearsal_data(df, splits):
    training_pool = pool_df(df, splits)

    rehearsal_df = training_pool.sample(
        frac=0.20,
        random_state=SEED
    )

    return rehearsal_df


# Evaluate the baseline, RBF SVR and linear SVR
def evaluate_svr_models(models, y_train, df_rows):
    y_true = df_rows[COLS["target"]].to_numpy()

    rbf_pred = predict_svr(models, df_rows, kernel="rbf")
    linear_pred = predict_svr(models, df_rows, kernel="linear")

    results = {
        "Baseline": mean_predictor_baseline(y_train, y_true),
        "RBF SVR": evaluate_all(y_true, rbf_pred),
        "Linear SVR": evaluate_all(y_true, linear_pred)
    }

    return pd.DataFrame(results).T


# Evaluate MLP predictions separately for each seed
def evaluate_mlp_models(y_true, mlp_predictions):
    results = []

    for seed, y_pred in enumerate(mlp_predictions):
        metrics = evaluate_all(y_true, y_pred)
        metrics["seed_index"] = seed
        results.append(metrics)

    return pd.DataFrame(results).set_index("seed_index")


# Calculate the mean and standard deviation across MLP seeds
def summarize_mlp_results(mlp_results):
    summary = pd.DataFrame({
        "mean": mlp_results.mean(),
        "std": mlp_results.std()
    })

    return summary


# Evaluate CNN predictions separately for each seed, as a secondary model.
def evaluate_cnn_models(y_true, cnn_predictions):
    results = []

    for seed, y_pred in enumerate(cnn_predictions):
        metrics = evaluate_all(y_true, y_pred)
        metrics["seed_index"] = seed
        results.append(metrics)

    return pd.DataFrame(results).set_index("seed_index")


# Compare SVR against each MLP seed using bootstrap confidence intervals
def compare_bootstrap(y_true, svr_pred, mlp_predictions):
    results = []

    for seed, mlp_pred in enumerate(mlp_predictions):
        result = bootstrap_rmse_diff_ci(
            y_true, svr_pred, mlp_pred
        )

        result["seed_index"] = seed

        result["excludes_zero"] = (
            result["lo"] > 0 or result["hi"] < 0
        )

        results.append(result)

    return pd.DataFrame(results).set_index("seed_index")


# Perform residual analysis on RBF SVR predictions
def analyze_svr(models, df_rows):
    y_true = df_rows[COLS["target"]].to_numpy()
    y_pred = predict_svr(models, df_rows, kernel="rbf")

    residuals = residual_table(y_true, y_pred, df_rows)

    return residuals


# Save residual analysis tables and graphs
def save_residual_analysis(residuals, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = residuals["actual"].to_numpy()
    y_pred = residuals["predicted"].to_numpy()

    error_by_risk(residuals).to_csv(
        output_dir / "error_by_risk.csv"
    )

    worst_predictions(residuals).to_csv(
        output_dir / "worst_predictions.csv",
        index=False
    )

    features = [
        COLS["salary"],
        COLS["experience"],
        COLS["ai_exposure"],
        COLS["tech_growth"],
        *COLS["skills"]
    ]

    for feature in features:
        systematic_error(residuals, feature).to_csv(
            output_dir / f"systematic_error_{feature}.csv"
        )

    plots = [
        (plot_predictions, "actual_vs_predicted"),
        (plot_residuals, "residual_plot"),
        (plot_residuals_histogram, "residual_histogram"),
        (plot_qq, "qq_plot")
    ]

    for plot_function, filename in plots:
        plot_function(y_true, y_pred)

        plt.tight_layout()
        plt.savefig(
            output_dir / f"{filename}.png",
            dpi=150
        )

        plt.close()

    print("High-risk RMSE:", high_risk_rmse(residuals))
    print("Heteroscedasticity:", heteroscedasticity_check(residuals))


# Save model evaluation results
def save_evaluation_results(results, output_dir, mode):
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / f"{mode}_results.csv")

    print("Evaluation results saved to:", output_dir)


# Save MLP evaluation results when predictions become available
def save_mlp_results(y_true, svr_pred, mlp_predictions, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    mlp_results = evaluate_mlp_models(y_true, mlp_predictions)
    mlp_summary = summarize_mlp_results(mlp_results)

    bootstrap_results = compare_bootstrap(
        y_true, svr_pred, mlp_predictions
    )

    mlp_results.to_csv(output_dir / "mlp_results.csv")
    mlp_summary.to_csv(output_dir / "mlp_summary.csv")
    bootstrap_results.to_csv(output_dir / "bootstrap_results.csv")

    print("\nMLP Results:")
    print(mlp_results)

    print("\nMLP Summary:")
    print(mlp_summary)

    print("\nBootstrap Comparison:")
    print(bootstrap_results)

    significant = bootstrap_results["excludes_zero"].sum()

    print(
        f"\nConfidence intervals excluding zero: "
        f"{significant}/{len(bootstrap_results)}"
    )

    return mlp_results, mlp_summary, bootstrap_results


# Generate a Markdown evaluation report
def save_markdown_report(
    results, residuals, splits, output_dir,
    mlp_summary, bootstrap_results,
    cnn_summary, cnn_bootstrap, manifest, mode
):
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    report = f"# {mode.replace('_', ' ').title()} Results\n\n"

    if mode == "rehearsal":
        report += "**REHEARSAL ONLY - NOT FINAL RESULTS**\n\n"

    report += f"Daniel stand-in: {daniel.STAND_IN}\n\n"
    report += f"Hussain evaluation stand-in: {hussain.EVALUATION_STAND_IN}\n\n"
    report += f"Hussain analysis stand-in: {hussain.ANALYSIS_STAND_IN}\n\n"
    report += f"Hussain metrics stand-in: {hussain.METRICS_STAND_IN}\n\n"
    report += f"Hussain legacy conv-branch stand-in: {hussain.CONV_BRANCH_STAND_IN}\n\n"

    report += (
        f"Model Daniel stand-in: "
        f"{manifest['daniel_stand_in']}\n\n"
    )

    report += (
        f"Model Hussain legacy-component stand-in: "
        f"{manifest['hussain_stand_in']}\n\n"
    )

    report += f"Split fingerprint: {splits.fingerprint}\n\n"
    report += f"Git commit: {commit}\n\n"
    report += f"Model commit: {manifest['git_commit']}\n\n"

    report += "## Model Performance\n\n"
    report += results.to_markdown(floatfmt=".6f")
    report += "\n\n"

    report += "## MLP Mean and Standard Deviation\n\n"
    report += mlp_summary.to_markdown(floatfmt=".6f")
    report += "\n\n"

    report += "## SVR vs MLP Bootstrap Comparison\n\n"
    report += bootstrap_results.to_markdown(floatfmt=".6f")
    report += "\n\n"

    significant = bootstrap_results["excludes_zero"].sum()

    report += (
        f"Confidence intervals excluding zero: "
        f"{significant}/{len(bootstrap_results)}\n\n"
    )

    report += "Positive RMSE differences favor MLP.\n\n"

    report += "## CNN Summary (Secondary Model)\n\n"
    report += cnn_summary.to_markdown(floatfmt=".6f")
    report += "\n\n"

    report += "## SVR vs CNN Bootstrap Comparison\n\n"
    report += cnn_bootstrap.to_markdown(floatfmt=".6f")
    report += "\n\n"

    report += "## SVR Residual Analysis\n\n"

    report += (
        f"High-risk RMSE: "
        f"{high_risk_rmse(residuals):.6f}\n\n"
    )

    report += (
        f"Heteroscedasticity correlation: "
        f"{heteroscedasticity_check(residuals):.6f}\n\n"
    )

    report += "### Error by Risk Category\n\n"
    report += error_by_risk(residuals).to_markdown(floatfmt=".6f")
    report += "\n\n"

    report += "### Worst 10 Predictions\n\n"

    worst = worst_predictions(residuals)[
        [
            COLS["job_title"],
            "actual",
            "predicted",
            "residual",
            "absolute_error"
        ]
    ]

    report += worst.to_markdown(index=False, floatfmt=".6f")
    report += "\n\n"

    report += "## Limitations\n\n"
    report += "- The dataset is simulated.\n"
    report += "- Results do not establish real-world automation risk.\n"

    if mode == "rehearsal":
        report += "- Rehearsal uses training-pool data.\n"
        report += "- These are not official test results.\n"

    (output_dir / f"{mode}_results.md").write_text(
        report,
        encoding="utf-8"
    )


# Main evaluation pipeline
if __name__ == "__main__":
    args = parse_args()

    df, splits = load_all()

    manifest_path = (
        ARTIFACT_DIR / "zoey" / "models" / "manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    models = load_final_models()

    y_train = pool_df(df, splits)[COLS["target"]].to_numpy()

    if args.rehearsal:
        print(
            "REHEARSAL ON TRAINING DATA: "
            "PLUMBING TEST ONLY, NUMBERS ARE OPTIMISTIC"
        )

        mode = "rehearsal"
        df_rows = load_rehearsal_data(df, splits)

    else:
        mode = "final_test"
        df_rows = load_test_once(df, splits, confirm_final=True)

    output_dir = ARTIFACT_DIR / "hussain" / mode
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Evaluation rows:", len(df_rows))

    y_true = df_rows[COLS["target"]].to_numpy()

    results = evaluate_svr_models(
        models, y_train, df_rows
    )

    rbf_pred = predict_svr(models, df_rows, kernel="rbf")
    mlp_predictions = predict_mlp(models, df_rows)
    cnn_predictions = predict_cnn(models, df_rows)

    mlp_results, mlp_summary, bootstrap_results = save_mlp_results(
        y_true,
        rbf_pred,
        mlp_predictions,
        output_dir
    )

    cnn_results = evaluate_cnn_models(
        y_true, cnn_predictions
    )

    cnn_summary = summarize_mlp_results(cnn_results)

    cnn_bootstrap = compare_bootstrap(
        y_true,
        rbf_pred,
        cnn_predictions
    )

    cnn_results.to_csv(output_dir / "cnn_results.csv")
    cnn_summary.to_csv(output_dir / "cnn_summary.csv")
    cnn_bootstrap.to_csv(output_dir / "cnn_bootstrap_results.csv")

    results.loc["MLP Mean"] = mlp_results.mean()
    results.loc["CNN Mean"] = cnn_results.mean()

    residuals = analyze_svr(models, df_rows)

    save_residual_analysis(residuals, output_dir)

    save_evaluation_results(results, output_dir, mode)

    save_markdown_report(
        results,
        residuals,
        splits,
        output_dir,
        mlp_summary,
        bootstrap_results,
        cnn_summary,
        cnn_bootstrap,
        manifest,
        mode
    )

    print("\nModel Performance:")
    print(results)

    print(f"\n{mode} completed successfully.")
