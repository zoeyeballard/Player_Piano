from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

from piano.config import COLS


def compute_skill_order(train_df: pd.DataFrame) -> list[str]:
    skills = list(COLS["skills"])
    corr = train_df[skills].astype(np.float64).corr().to_numpy()
    corr = np.nan_to_num(corr, nan=0.0)  # constant column -> treat as uncorrelated
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    condensed = squareform(np.clip(dist, 0.0, None), checks=False)
    Z = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    return [skills[i] for i in leaves_list(Z)]


def shuffled_skill_order(seed: int) -> list[str]:
    """Seeded random permutation of the 10 skills (control condition)."""
    skills = list(COLS["skills"])
    perm = np.random.default_rng(seed).permutation(len(skills))
    return [skills[i] for i in perm]
