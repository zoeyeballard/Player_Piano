# STAND-IN Zoey skill correlation diagnostic.
"""Skill correlation diagnostics for CNN ordering studies."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from piano.config import ARTIFACT_DIR, COLS


def skill_correlation_summary(df_train):
    """Return Pearson/Spearman mean off-diagonal correlations and save a heatmap."""
    skills = df_train[COLS["skills"]]
    pearson = skills.corr(method="pearson").to_numpy()
    spearman = skills.corr(method="spearman").to_numpy()
    mask = ~np.eye(len(COLS["skills"]), dtype=bool)
    pearson_mean = float(np.abs(pearson[mask]).mean())
    spearman_mean = float(np.abs(spearman[mask]).mean())

    (ARTIFACT_DIR / "zoey").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(skills.corr(method="pearson"), cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
    sns.heatmap(skills.corr(method="spearman"), cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[0].set_title("Pearson")
    axes[1].set_title("Spearman")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "zoey" / "skill_corr.png", dpi=150)
    plt.close(fig)
    print(f"Mean absolute skill correlation - Pearson: {pearson_mean:.6f}")
    print(f"Mean absolute skill correlation - Spearman: {spearman_mean:.6f}")
    return {"pearson": pearson_mean, "spearman": spearman_mean}
