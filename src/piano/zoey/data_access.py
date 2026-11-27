# STAND-IN API scaffold (written by Zoey).
"""Zoey cross-validation data access API."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from piano.daniel.data import Splits


@dataclass
class FoldData:
    train: object
    val: object
    skill_order: list[str]
    train_ids: np.ndarray
    val_ids: np.ndarray


def load_all() -> tuple[pd.DataFrame, Splits]:
    raise NotImplementedError


def pool_df(df, splits) -> pd.DataFrame:
    raise NotImplementedError


def fold_features(
    df,
    splits,
    fold_i,
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> FoldData:
    raise NotImplementedError
