# STAND-IN API scaffold (written by Zoey).
"""Zoey cross-validation data access API."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from piano.daniel.data import (
    Splits,
    load_clean,
    load_splits,
    rows,
)
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order, shuffled_skill_order
from piano.config import COLS


@dataclass
class FoldData:
    train: object
    val: object
    skill_order: list[str]
    train_ids: np.ndarray
    val_ids: np.ndarray


def load_all() -> tuple[pd.DataFrame, Splits]:
    """Load cleaned data and persisted split IDs."""
    return load_clean(), load_splits()


def pool_df(df, splits) -> pd.DataFrame:
    """Return the union of fold train and validation rows, excluding test rows."""
    pool_ids = set()
    for fold in splits.folds:
        pool_ids.update(fold.train_idx.tolist())
        pool_ids.update(fold.val_idx.tolist())
    return rows(df, np.asarray(sorted(pool_ids), dtype=np.int64))


_fold_cache = {}


def fold_features(
    df,
    splits,
    fold_i,
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> FoldData:
    """Build train-only-fitted features for one cross-validation fold."""
    if order_mode not in {"clustered", "natural", "shuffled"}:
        raise ValueError("order_mode must be clustered, natural, or shuffled")
    if fold_i < 0 or fold_i >= len(splits.folds):
        raise IndexError("fold_i is outside the available folds")

    fold = splits.folds[fold_i]
    train_df = rows(df, fold.train_idx)
    val_df = rows(df, fold.val_idx)

    if skill_order is not None:
        order = list(skill_order)
    elif order_mode == "clustered":
        order = compute_skill_order(train_df)
    elif order_mode == "shuffled":
        order = shuffled_skill_order(shuffle_seed)
    else:
        order = list(COLS["skills"])

    key = (fold_i, tuple(order), tuple(fold.train_idx.tolist()), tuple(fold.val_idx.tolist()))
    if key not in _fold_cache:
        preprocessor = Preprocessor(skill_order=order).fit(train_df)
        _fold_cache[key] = (
            preprocessor.transform(train_df),
            preprocessor.transform(val_df),
        )
    train_features, val_features = _fold_cache[key]
    return FoldData(
        train=train_features,
        val=val_features,
        skill_order=order,
        train_ids=np.asarray(fold.train_idx, dtype=np.int64).copy(),
        val_ids=np.asarray(fold.val_idx, dtype=np.int64).copy(),
    )
