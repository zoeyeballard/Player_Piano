"""Run pool-only Phase 2 signal diagnostics. No held-out test rows are read."""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from piano.config import COLS, SEED
from piano.daniel.data import load_clean, load_splits
from piano.zoey.data_access import pool_df
from piano.zoey.diagnostics import (
    flexible_cv,
    job_title_diagnostic,
    permutation_baseline_mlp,
    permutation_baseline_rbf,
    posthoc_title_cv,
    skill_correlation_summary,
    target_structure,
    univariate_screen,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "diagnostics"
RBF_PARAMS = {
    "kernel": "rbf",
    "C": 0.31622776601683794,
    "epsilon": 0.0075,
    "gamma": 0.0001,
}


def save_target_figures(pool):
    target = pool[COLS["target"]].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(target, bins=30, edgecolor="black")
    ax.set_title("Automation Probability - [POOL, diagnostic]")
    ax.set_xlabel("Automation_Probability_2030")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUTPUT / "target_histogram.png", dpi=150)
    plt.close(fig)


def save_permutation_histogram(name, real, permuted, p_value):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(permuted, bins=12, edgecolor="black")
    ax.axvline(real, color="red", linewidth=2, label=f"Real CV RMSE = {real:.6f}")
    ax.set_title(f"{name} label permutation - [CV OOF]")
    ax.set_xlabel("CV RMSE")
    ax.set_ylabel("Permutation count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{name.lower()}_permutation.png", dpi=150)
    plt.close(fig)
    print(f"{name}: real={real:.6f}, permutation_p={p_value:.6f}")


def main():
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = load_clean()
    splits = load_splits()
    assert splits.fingerprint == "ac599db668cc"
    pool = pool_df(df, splits)
    assert len(pool) == 2400
    assert len(set(pool["row_id"]).intersection(set(splits.test_idx.tolist()))) == 0
    print("Split fingerprint:", splits.fingerprint)
    print("Pool rows:", len(pool), "[POOL, diagnostic]")

    target, quantiles, category_summary = target_structure(pool)
    pd.DataFrame({"quantile": quantiles.keys(), "target": quantiles.values()}).to_csv(
        OUTPUT / "target_quantiles.csv", index=False
    )
    category_summary.to_csv(OUTPUT / "target_by_risk_category.csv")
    save_target_figures(pool)

    print("Target quantiles:")
    print(pd.DataFrame({"quantile": quantiles.keys(), "target": quantiles.values()}).to_string(index=False))
    print("Target by risk:")
    print(category_summary)

    screening = univariate_screen(pool, n_boot=2000)
    screening.to_csv(OUTPUT / "univariate_screen.csv", index=False)
    screening["abs_pearson"] = screening["pearson"].abs()
    screening["abs_spearman"] = screening["spearman"].abs()
    print("Univariate screening:")
    print(screening.sort_values("abs_spearman", ascending=False).to_string(index=False))

    title_summary, eta_squared, anova_f, anova_p = job_title_diagnostic(pool)
    title_summary.to_csv(OUTPUT / "job_title_summary.csv")
    pd.DataFrame([{
        "distinct_titles": pool[COLS["job_title"]].nunique(),
        "eta_squared": eta_squared,
        "anova_f": anova_f,
        "anova_p": anova_p,
        "overall_sd": float(pool[COLS["target"]].std(ddof=1)),
    }]).to_csv(OUTPUT / "job_title_anova.csv", index=False)
    print("Distinct job titles:", pool[COLS["job_title"]].nunique())
    print(title_summary)
    print(f"eta_squared={eta_squared:.6f}, anova_f={anova_f:.6f}, anova_p={anova_p:.3e}")

    skill_summary = skill_correlation_summary(pool)
    print("Skill correlation summary:", skill_summary)

    rbf_real, rbf_perm, rbf_p = permutation_baseline_rbf(
        df, splits, RBF_PARAMS, n_permutations=50
    )
    save_permutation_histogram("RBF_SVR", rbf_real, rbf_perm, rbf_p)

    mlp_real, mlp_perm, mlp_p = permutation_baseline_mlp(
        df, splits, n_permutations=10
    )
    save_permutation_histogram("MLP", mlp_real, mlp_perm, mlp_p)

    flexible = flexible_cv(df, splits)
    flexible.to_csv(OUTPUT / "flexible_cv.csv", index=False)
    print("Flexible CV:")
    print(flexible)

    posthoc = posthoc_title_cv(df, splits, RBF_PARAMS)
    posthoc.to_csv(OUTPUT / "posthoc_job_title_cv.csv", index=False)
    print("Post-hoc Job_Title CV:")
    print(posthoc)

    max_row = screening.loc[screening["abs_spearman"].idxmax()]
    ci_excludes_zero = (
        ((screening["pearson_lo"] > 0) | (screening["pearson_hi"] < 0)).sum()
        + ((screening["spearman_lo"] > 0) | (screening["spearman_hi"] < 0)).sum()
    )
    summary_lines = [
        f"- [POOL] The target is bounded and the 2400-row pool has mean {pool[COLS['target']].mean():.6f} and median {pool[COLS['target']].median():.6f}.",
        f"- [POOL] Risk-category targets are strongly separated: Low {category_summary.loc['Low', 'min']:.3f}-{category_summary.loc['Low', 'max']:.3f}, Medium {category_summary.loc['Medium', 'min']:.3f}-{category_summary.loc['Medium', 'max']:.3f}, High {category_summary.loc['High', 'min']:.3f}-{category_summary.loc['High', 'max']:.3f}.",
        f"- [POOL] No univariate feature was overwhelmingly predictive; the largest absolute Spearman correlation was {max_row['abs_spearman']:.6f} for {max_row['feature']}. Bootstrap CIs excluded zero for {ci_excludes_zero} of 30 method/feature pairs.",
        f"- [POOL] Job_Title has {pool[COLS['job_title']].nunique()} levels, eta-squared {eta_squared:.6f}, and one-way ANOVA F={anova_f:.3f} (p={anova_p:.3e}).",
        f"- [CV OOF] RBF-SVR real RMSE={rbf_real:.6f}; the 50 label permutations give p={rbf_p:.3f}.",
        f"- [CV OOF] MLP real RMSE={mlp_real:.6f} with 100 epochs; the 10 label permutations give p={mlp_p:.3f}.",
        f"- [CV OOF] Flexible RF/GB and the exploratory title models are reported below; the Job_Title result is post hoc and never evaluated on the test set.",
    ]
    with (OUTPUT / "SUMMARY.md").open("w", encoding="utf-8") as handle:
        handle.write("# Pool-Only Phase 2 Signal Diagnostics\n\n")
        handle.write("## Summary\n\n")
        handle.write("\n".join(summary_lines))
        handle.write("\n\n## Diagnostic Tables\n\n")
        handle.write("- [POOL] Target quantiles: `target_quantiles.csv`\n")
        handle.write("- [POOL] Target by risk category: `target_by_risk_category.csv`\n")
        handle.write("- [POOL] Univariate correlations and mutual information: `univariate_screen.csv`\n")
        handle.write("- [POOL] Job title means and ANOVA: `job_title_summary.csv`, `job_title_anova.csv`\n")
        handle.write("- [CV OOF] Permutation baselines: `rbf_svr_permutation.png`, `mlp_permutation.png`\n")
        handle.write("- [CV OOF] Flexible-model sanity check: `flexible_cv.csv`\n")
        handle.write("- [CV OOF] Post-hoc title check: `posthoc_job_title_cv.csv`\n")
        handle.write("\n## All model diagnostics\n\n")
        handle.write(pd.concat([
            flexible.assign(section="Flexible CV"),
            posthoc.assign(section="Post-hoc with Job_Title"),
        ], ignore_index=True).to_markdown(index=False))

    print(f"Diagnostics elapsed_seconds={time.perf_counter() - started:.2f}")
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
