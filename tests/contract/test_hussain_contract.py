import numpy as np
import pytest
import torch

import piano.hussain as hussain
from piano.hussain.conv_branch import ConvBranch
from piano.hussain.metrics import (
    bootstrap_rmse_diff_ci,
    mae,
    mean_predictor_baseline,
    r2,
    rmse,
)


def test_hussain_implementation_status_is_component_specific():
    assert hussain.STAND_IN is False
    assert hussain.EVALUATION_STAND_IN is False
    assert hussain.ANALYSIS_STAND_IN is False
    assert hussain.METRICS_STAND_IN is True
    assert hussain.CONV_BRANCH_STAND_IN is True
    assert hussain.LEGACY_STAND_IN is True


def test_metrics_hand_computed():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert rmse(y_true, y_pred) == 0.0
    assert mae(y_true, y_pred) == 0.0
    assert r2(y_true, y_pred) == 1.0

    mean_pred = np.full(3, np.mean(y_true))
    assert r2(y_true, mean_pred) == 0.0

    bad_pred = np.array([3.0, 1.0, 2.0])
    assert r2(y_true, bad_pred) < 0


def test_mean_predictor_uses_train_mean():
    result = mean_predictor_baseline([1.0, 1.0, 1.0], [3.0, 5.0])
    assert result["rmse"] == pytest.approx(np.sqrt(10))
    assert result["mae"] == 3.0


def test_bootstrap_is_deterministic_and_respects_sign():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred_a = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    pred_b = y_true.copy()
    first = bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=500, seed=42)
    second = bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=500, seed=42)
    assert first == second
    assert first["diff"] > 0
    assert first["lo"] <= first["diff"] <= first["hi"]

    identical = bootstrap_rmse_diff_ci(y_true, pred_b, pred_b, n_boot=500, seed=42)
    assert identical["diff"] == 0.0
    assert identical["lo"] <= 0 <= identical["hi"]


@pytest.mark.parametrize("n_filters", [4, 16])
@pytest.mark.parametrize("kernel_size", [2, 3, 4, 5])
def test_conv_branch_contract(n_filters, kernel_size):
    branch = ConvBranch(
        n_skills=10,
        n_filters=n_filters,
        kernel_size=kernel_size,
        out_dim=32,
        dropout=0.0,
    )
    x = torch.randn(8, 10, requires_grad=True)
    y = branch(x)
    assert branch.out_dim == 32
    assert y.shape == (8, 32)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_conv_branch_is_not_permutation_invariant():
    torch.manual_seed(42)
    branch = ConvBranch(n_skills=10, n_filters=8, kernel_size=3, out_dim=12, dropout=0.0)
    x = torch.randn(5, 10)
    original = branch(x).detach()
    permuted = branch(x[:, torch.randperm(10)]).detach()
    assert not torch.allclose(original, permuted)
