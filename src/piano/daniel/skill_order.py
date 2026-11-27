# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Correlation-based and shuffled skill ordering."""

import numpy as np
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list

from piano.config import ARTIFACT_DIR, COLS


def compute_skill_order(train_df) -> list[str]:
    """Cluster skill features by absolute correlation and return a leaf order."""
    skills = COLS["skills"]
    values = train_df[skills].to_numpy(dtype=np.float64)
    correlation = np.corrcoef(values, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    distance = np.clip(1.0 - np.abs(correlation), 0.0, 2.0)
    condensed = distance[np.triu_indices(len(skills), k=1)]
    hierarchy = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    order = leaves_list(hierarchy).tolist()
    return [skills[index] for index in order]


def shuffled_skill_order(seed: int) -> list[str]:
    """Return a deterministic random permutation of the 10 skill names."""
    rng = np.random.default_rng(seed)
    order = list(COLS["skills"])
    rng.shuffle(order)
    return order


def skill_correlation_report(train_df) -> float:
    """Save a skill correlation heatmap and return its mean absolute off-diagonal value."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    skills = COLS["skills"]
    correlation = train_df[skills].corr(method="pearson")
    mask = np.eye(len(skills), dtype=bool)
    off_diagonal = correlation.to_numpy()[~mask]
    mean_absolute = float(np.nanmean(np.abs(off_diagonal)))

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        correlation,
        annot=False,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Skill Correlation Matrix")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "skill_corr.png", dpi=150)
    plt.close(fig)
    print(f"Mean absolute off-diagonal skill correlation: {mean_absolute:.6f}")
    return mean_absolute
