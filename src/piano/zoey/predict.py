# STAND-IN API scaffold (written by Zoey).
"""Zoey final-model loading and prediction API."""

import numpy as np


class FinalModels:
    pass


def load_final_models() -> "FinalModels":
    raise NotImplementedError


def predict_svr(models, df_rows, kernel="rbf") -> np.ndarray:
    raise NotImplementedError


def predict_cnn(models, df_rows) -> np.ndarray:
    raise NotImplementedError
