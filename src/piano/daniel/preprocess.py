# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Preprocessing contract stubs."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class FeatureSet:
    X_tab: np.ndarray
    X_skills: np.ndarray
    X_all: np.ndarray
    y: np.ndarray
    tab_names: list[str]
    skill_names: list[str]


class Preprocessor:
    def __init__(self, skill_order: list[str] | None = None):
        raise NotImplementedError

    def fit(self, train_df) -> "Preprocessor":
        raise NotImplementedError

    def transform(self, df) -> FeatureSet:
        raise NotImplementedError
