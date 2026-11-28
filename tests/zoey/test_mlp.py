from types import SimpleNamespace

import numpy as np
import torch

import piano.daniel.skill_order as skill_order_module
import piano.zoey.data_access as data_access
from piano.daniel.data import load_clean, load_splits
from piano.zoey.data_access import fold_features
from piano.zoey.mlp_net import (
    MLP,
    MLPConfig,
    count_params,
    neural_model_parameter_counts,
)
from piano.zoey.mlp_tuning import cv_mlp
from piano.zoey.train import fit_mlp, predict_mlp_model


def test_mlp_output_shape_and_range():
    model = MLP(in_dim=15, hidden=(32, 16), dropout=0.1)
    prediction = model(torch.randn(12, 15))
    assert prediction.shape == (12,)
    assert torch.isfinite(prediction).all()
    assert torch.all(prediction > 0) and torch.all(prediction < 1)


def test_mlp_overfits_64_training_rows():
    df, splits = load_clean(), load_splits()
    fold = fold_features(df, splits, 0, order_mode="natural")
    idx = np.arange(64)
    train_fs = SimpleNamespace(
        X_all=fold.train.X_all[idx],
        y=fold.train.y[idx],
    )
    cfg = MLPConfig(
        lr=0.01,
        weight_decay=0.0,
        batch_size=64,
        epochs=300,
        hidden=(64, 32),
        dropout=0.0,
    )
    model, _ = fit_mlp(cfg, train_fs, seed=7, device="cpu")
    baseline_mse = float(np.mean((train_fs.y - train_fs.y.mean()) ** 2))
    fitted_mse = float(np.mean((predict_mlp_model(model, train_fs) - train_fs.y) ** 2))
    assert fitted_mse < 0.5 * baseline_mse


def test_mlp_cpu_training_is_deterministic():
    df, splits = load_clean(), load_splits()
    fold = fold_features(df, splits, 0, order_mode="natural")
    idx = np.arange(64)
    train_fs = SimpleNamespace(
        X_all=fold.train.X_all[idx],
        y=fold.train.y[idx],
    )
    cfg = MLPConfig(
        lr=0.001,
        batch_size=32,
        epochs=3,
        hidden=(16,),
        dropout=0.0,
    )
    first, _ = fit_mlp(cfg, train_fs, seed=15, device="cpu")
    second, _ = fit_mlp(cfg, train_fs, seed=15, device="cpu")
    different, _ = fit_mlp(cfg, train_fs, seed=16, device="cpu")
    first_pred = predict_mlp_model(first, train_fs, device="cpu")
    second_pred = predict_mlp_model(second, train_fs, device="cpu")
    different_pred = predict_mlp_model(different, train_fs, device="cpu")
    np.testing.assert_allclose(first_pred, second_pred, rtol=0, atol=1e-6)
    assert not np.allclose(first_pred, different_pred, rtol=0, atol=1e-7)


def test_mlp_cv_oof_covers_pool_without_test_rows(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("MLP must not compute skill ordering")

    monkeypatch.setattr(skill_order_module, "compute_skill_order", forbidden)
    monkeypatch.setattr(data_access, "compute_skill_order", forbidden)

    df, splits = load_clean(), load_splits()
    test_ids = set(splits.test_idx.tolist())
    for fold_i in range(len(splits.folds)):
        features = fold_features(df, splits, fold_i, order_mode="natural")
        assert test_ids.isdisjoint(set(features.train_ids.tolist()))
        assert test_ids.isdisjoint(set(features.val_ids.tolist()))

    cfg = MLPConfig(
        lr=0.001,
        batch_size=256,
        epochs=1,
        hidden=(8,),
        dropout=0.0,
    )
    result = cv_mlp(cfg, df, splits, seeds=(0,))
    pool_ids = set()
    for fold in splits.folds:
        pool_ids.update(fold.val_idx.tolist())
    assert result.oof_pred.shape == (1, len(pool_ids))
    assert set(result.oof_row_ids.tolist()) == pool_ids
    assert len(result.oof_row_ids) == 2400
    assert np.isfinite(result.oof_pred).all()
    assert test_ids.isdisjoint(set(result.oof_row_ids.tolist()))


def test_parameter_count_helpers():
    model = MLP(in_dim=15, hidden=(64, 32), dropout=0.1)
    assert count_params(model) > 0
    counts = neural_model_parameter_counts()
    assert set(counts) == {"cnn", "mlp"}
    assert counts["cnn"] > 0
    assert counts["mlp"] == count_params(model)
