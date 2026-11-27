# STAND-IN metrics implementation (written by Zoey). Replace with Hussain's; must pass tests/contract.
"""Regression metrics and paired-bootstrap utilities."""

import numpy as np

from piano.config import SEED


def _arrays(y_true, y_pred):
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics inputs must contain only finite values")
    return true, pred


def rmse(y_true, y_pred) -> float:
    """Return root mean squared error."""
    true, pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Return mean absolute error."""
    true, pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def r2(y_true, y_pred) -> float:
    """Return coefficient of determination."""
    true, pred = _arrays(y_true, y_pred)
    if len(true) == 0:
        raise ValueError("Cannot calculate R2 for empty inputs")
    residual = float(np.sum((true - pred) ** 2))
    total = float(np.sum((true - np.mean(true)) ** 2))
    if total == 0:
        return 1.0 if residual == 0 else 0.0
    return float(1.0 - residual / total)


def evaluate_all(y_true, y_pred) -> dict:
    """Return RMSE, MAE, and R2 for predictions."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
    }


def mean_predictor_baseline(y_train, y_eval) -> dict:
    """Evaluate a constant predictor equal to the training mean."""
    train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    if len(train) == 0:
        raise ValueError("y_train cannot be empty")
    pred = np.full(len(np.asarray(y_eval).reshape(-1)), float(np.mean(train)))
    return evaluate_all(y_eval, pred)


def bootstrap_rmse_diff_ci(
    y_true,
    pred_a,
    pred_b,
    n_boot=2000,
    alpha=0.05,
    seed=SEED,
) -> dict:
    """Return paired-bootstrap RMSE difference CI for RMSE(a) - RMSE(b)."""
    true, a = _arrays(y_true, pred_a)
    _, b = _arrays(y_true, pred_b)
    if len(true) == 0:
        raise ValueError("Cannot bootstrap empty inputs")
    rng = np.random.default_rng(seed)
    differences = np.empty(int(n_boot), dtype=np.float64)
    for index in range(int(n_boot)):
        rows = rng.integers(0, len(true), size=len(true))
        differences[index] = rmse(true[rows], a[rows]) - rmse(true[rows], b[rows])
    lower = float(np.quantile(differences, alpha / 2))
    upper = float(np.quantile(differences, 1 - alpha / 2))
    return {
        "diff": rmse(true, a) - rmse(true, b),
        "lo": lower,
        "hi": upper,
    }
