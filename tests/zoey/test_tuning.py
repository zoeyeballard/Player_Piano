import numpy as np

from piano.daniel.data import load_clean, load_splits
from piano.zoey.cnn_tuning import CVResult, best_epoch_from_curves, cv_cnn
from piano.zoey.piano_net import CNNConfig


def test_best_epoch_from_synthetic_curve():
    curve = np.abs(np.arange(20, dtype=np.float64) - 7) + 1
    curves = {
        "val_rmse": np.repeat(curve[None, None, :], 2, axis=0).repeat(2, axis=1)
    }
    epoch, value = best_epoch_from_curves(curves, smooth=3)
    assert epoch == 8
    assert value <= 2.0


def test_cv_cnn_tiny_config_covers_pool():
    df, splits = load_clean(), load_splits()
    cfg = CNNConfig(
        lr=0.001,
        batch_size=64,
        epochs=2,
        dense_hidden=(8,),
        dense_dropout=0.0,
        head_hidden=8,
        conv_n_filters=4,
        conv_out_dim=4,
        conv_dropout=0.0,
    )
    result = cv_cnn(cfg, df, splits, seeds=(0,))
    pool_ids = set()
    for fold in splits.folds:
        pool_ids.update(fold.train_idx.tolist())
        pool_ids.update(fold.val_idx.tolist())
    assert result.per_seed_fold_rmse.shape == (1, 5)
    assert set(result.oof_row_ids.tolist()) == pool_ids
    assert len(result.oof_row_ids) == 2400
    assert np.isfinite(result.oof_pred).all()
