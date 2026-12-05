import numpy as np
import torch

from piano.config import COLS
from piano.daniel.data import load_clean, load_splits
from piano.zoey.data_access import fold_features
from piano.zoey.piano_net import CNNConfig, PianoNet
from piano.zoey.train import fit_cnn, predict


def test_piano_net_shape_range_and_order():
    df, splits = load_clean(), load_splits()
    fold = fold_features(df, splits, 0)
    cfg = CNNConfig(batch_size=16, epochs=2)
    net = PianoNet(cfg, tab_dim=fold.train.X_tab.shape[1])
    with torch.no_grad():
        output = net(
            torch.as_tensor(fold.train.X_tab[:17], dtype=torch.float32),
            torch.as_tensor(fold.train.X_skills[:17], dtype=torch.float32),
        )
    assert output.shape == (17,)
    assert torch.isfinite(output).all()
    assert torch.all(output > 0) and torch.all(output < 1)
    natural = fold_features(df, splits, 0, "natural")
    shuffled = fold_features(df, splits, 0, "shuffled", shuffle_seed=91)
    assert fold.skill_order == fold.train.skill_names
    assert natural.skill_order == COLS["skills"]
    assert shuffled.skill_order != COLS["skills"]


def test_cnn_overfit_improves_training_mse():
    df, splits = load_clean(), load_splits()
    fold = fold_features(df, splits, 0)
    indices = np.linspace(0, len(fold.train.y) - 1, 64, dtype=int)
    class Small:
        X_tab = fold.train.X_tab[indices]
        X_skills = fold.train.X_skills[indices]
        y = fold.train.y[indices]

    small = Small()
    cfg = CNNConfig(
        lr=0.003,
        batch_size=64,
        epochs=300,
        dense_hidden=(32, 16),
        dense_dropout=0.0,
        head_hidden=16,
        conv_n_filters=8,
        conv_out_dim=12,
        conv_dropout=0.0,
    )
    model, history = fit_cnn(cfg, small, seed=7, device="cpu")
    initial_mse = np.mean((small.y - np.full(len(small.y), small.y.mean())) ** 2)
    final_mse = np.mean((predict(model, small, device="cpu") - small.y) ** 2)
    assert final_mse < 0.5 * initial_mse


def test_cnn_determinism_on_cpu():
    df, splits = load_clean(), load_splits()
    fold = fold_features(df, splits, 0)
    cfg = CNNConfig(
        lr=0.001,
        batch_size=64,
        epochs=3,
        dense_hidden=(16,),
        dense_dropout=0.0,
        conv_n_filters=8,
        conv_out_dim=8,
        conv_dropout=0.0,
    )
    _, first = fit_cnn(cfg, fold.train, fold.val, seed=5, device="cpu")
    _, second = fit_cnn(cfg, fold.train, fold.val, seed=5, device="cpu")
    _, other = fit_cnn(cfg, fold.train, fold.val, seed=6, device="cpu")
    assert abs(first["val_rmse"][-1] - second["val_rmse"][-1]) <= 1e-6
    assert abs(first["val_rmse"][-1] - other["val_rmse"][-1]) > 0
