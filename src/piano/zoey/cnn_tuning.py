# STAND-IN API scaffold (written by Zoey).
"""Zoey CNN cross-validation tuning API."""

from dataclasses import dataclass
import numpy as np


@dataclass
class CVResult:
    per_seed_fold_rmse: np.ndarray
    mean_rmse: float
    sd_rmse: float
    oof_pred: np.ndarray
    oof_row_ids: np.ndarray


def cv_cnn(
    cfg,
    df,
    splits,
    seeds=(0,),
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> CVResult:
    raise NotImplementedError


def cv_curves(
    cfg,
    df,
    splits,
    max_epochs=150,
    seeds=(0,),
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> dict:
    raise NotImplementedError


def best_epoch_from_curves(curves, smooth=5) -> tuple[int, float]:
    raise NotImplementedError
