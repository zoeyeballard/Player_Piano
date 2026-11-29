from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from piano.config import SEED
from piano.daniel.preprocess import JOB_PREFIX, FeatureSet


def feature_groups(feature_names: list[str]) -> dict[str, list[int]]:
    """Map original feature name -> column indices in X_all (job-title one-hots grouped)."""
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(feature_names):
        key = JOB_PREFIX.rstrip("=") if name.startswith(JOB_PREFIX) else name
        groups.setdefault(key, []).append(i)
    return groups


def permutation_importance(
    predict_fn,
    features: FeatureSet,
    n_repeats: int = 20,
    seed: int = SEED,
) -> pd.DataFrame:
    """Increase in RMSE when each feature (group) is shuffled across rows.

    Use held-out rows (a validation fold or the test set) so the importance
    reflects generalisation, not memorisation. Returns feature,
    importance_mean, importance_std, sorted by importance_mean descending.
    """
    X = np.asarray(features.X_all, dtype=np.float32)
    y = np.asarray(features.y, dtype=np.float64)
    base = float(np.sqrt(np.mean((y - np.asarray(predict_fn(X), dtype=np.float64).ravel()) ** 2)))
    rng = np.random.default_rng(seed)

    records = []
    for name, cols in feature_groups(features.feature_names).items():
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            pred = np.asarray(predict_fn(Xp), dtype=np.float64).ravel()
            deltas.append(float(np.sqrt(np.mean((y - pred) ** 2))) - base)
        records.append({"feature": name, "importance_mean": np.mean(deltas), "importance_std": np.std(deltas)})
    out = pd.DataFrame(records).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out.attrs["baseline_rmse"] = base
    return out


def compare_rankings(a: pd.DataFrame, b: pd.DataFrame, a_label: str = "svr", b_label: str = "mlp") -> pd.DataFrame:
    """Side-by-side ranks of two permutation_importance tables plus Spearman rho.

    Returns feature, <a>_importance, <a>_rank, <b>_importance, <b>_rank.
    ``result.attrs['spearman_rho']`` / ``['spearman_p']`` measure agreement.
    """
    left = a[["feature", "importance_mean"]].rename(columns={"importance_mean": f"{a_label}_importance"})
    right = b[["feature", "importance_mean"]].rename(columns={"importance_mean": f"{b_label}_importance"})
    merged = left.merge(right, on="feature", how="inner")
    for label in (a_label, b_label):
        merged[f"{label}_rank"] = merged[f"{label}_importance"].rank(ascending=False, method="min").astype(int)
    merged = merged[["feature", f"{a_label}_importance", f"{a_label}_rank", f"{b_label}_importance", f"{b_label}_rank"]]
    merged = merged.sort_values(f"{a_label}_rank").reset_index(drop=True)
    rho, p = spearmanr(merged[f"{a_label}_importance"], merged[f"{b_label}_importance"])
    merged.attrs["spearman_rho"] = float(rho)
    merged.attrs["spearman_p"] = float(p)
    return merged
