# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Split and cleaned-data contract stubs."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from piano.config import SEED


@dataclass
class Fold:
    train_idx: np.ndarray
    val_idx: np.ndarray


@dataclass
class Splits:
    test_idx: np.ndarray
    folds: list[Fold]
    seed: int
    fingerprint: str


def load_clean() -> pd.DataFrame:
    """Load and clean the raw data."""
    raise NotImplementedError


def make_splits(
    df,
    seed=SEED,
    test_size=0.2,
    n_folds=5,
) -> Splits:
    """Create stable stratified train/test and cross-validation splits."""
    raise NotImplementedError


def load_splits() -> Splits:
    """Load the saved split artifact."""
    raise NotImplementedError


def rows(df, idx) -> pd.DataFrame:
    """Select rows by stable row_id values."""
    raise NotImplementedError
