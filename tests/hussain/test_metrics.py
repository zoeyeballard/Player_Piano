import numpy as np
import pytest
from piano.hussain.metrics import (
    rmse,
    mae,
    r2,
    bootstrap_rmse_diff_ci
)

# Verify metrics against manually calculated values
def test_metrics_hand_calculated():
    y_true = np.array([0.2, 0.4, 0.6])
    y_pred = np.array([0.3, 0.4, 0.5])

    assert rmse(y_true, y_pred) == pytest.approx(0.08164966)
    assert mae(y_true, y_pred) == pytest.approx(0.06666667)
    assert r2(y_true, y_pred) == pytest.approx(0.75)


# Verify metrics when predictions are perfectly accurate
def test_perfect_predictions():
    y_true = np.array([0.2, 0.4, 0.6])
    y_pred = np.array([0.2, 0.4, 0.6])

    assert rmse(y_true, y_pred) == pytest.approx(0.0)
    assert mae(y_true, y_pred) == pytest.approx(0.0)
    assert r2(y_true, y_pred) == pytest.approx(1.0)


# Verify R2 when predictions equal the actual mean
def test_mean_predictions():
    y_true = np.array([0.2, 0.4, 0.6])
    y_pred = np.full(len(y_true), np.mean(y_true))

    assert r2(y_true, y_pred) == pytest.approx(0.0)


# Verify bootstrap results for identical predictions
def test_bootstrap_identical_predictions():
    y_true = np.array([0.2, 0.4, 0.6])
    y_pred = np.array([0.3, 0.4, 0.5])

    result = bootstrap_rmse_diff_ci(y_true, y_pred, y_pred)

    assert result["diff"] == pytest.approx(0.0)
    assert result["lo"] <= 0 <= result["hi"]


# Verify bootstrap detects a better model
def test_bootstrap_better_model():
    y_true = np.array([0.2, 0.4, 0.6])
    pred_a = np.array([0.4, 0.6, 0.8])
    pred_b = np.array([0.2, 0.4, 0.6])

    result = bootstrap_rmse_diff_ci(y_true, pred_a, pred_b)

    assert result["diff"] > 0
    assert result["lo"] > 0


# Verify reproducibility using the same random seed
def test_bootstrap_reproducibility():
    y_true = np.array([0.2, 0.4, 0.6])
    pred_a = np.array([0.3, 0.5, 0.8])
    pred_b = np.array([0.2, 0.5, 0.6])

    result1 = bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, seed=42)

    result2 = bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, seed=42)

    assert result1 == result2