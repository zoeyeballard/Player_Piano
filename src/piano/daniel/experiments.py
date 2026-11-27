# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Experiment contract stubs."""

import pandas as pd


def linear_svr_coefficients(train_df) -> pd.DataFrame:
    """Fit linear SVR and return standardized feature coefficients."""
    raise NotImplementedError


def run_shuffled_control(train_eval_fn, n_shuffles=5, seed=42) -> pd.DataFrame:
    """Compare clustered skill order with seeded shuffled orders."""
    raise NotImplementedError
