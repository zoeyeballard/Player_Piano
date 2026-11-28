# STAND-IN Zoey CNN training implementation.
"""Deterministic PyTorch training helpers for the Piano CNN."""

import random

import numpy as np
import torch

from piano.zoey.piano_net import PianoNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_cnn(cfg, train_fs, val_fs=None, seed=0, epochs=None, device=None):
    """Train PianoNet with Adam and MSE; return model and per-epoch history."""
    seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = PianoNet(cfg, tab_dim=train_fs.X_tab.shape[1]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = torch.nn.MSELoss()
    epoch_count = cfg.epochs if epochs is None else epochs
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    x_tab = torch.as_tensor(train_fs.X_tab, dtype=torch.float32)
    x_skills = torch.as_tensor(train_fs.X_skills, dtype=torch.float32)
    y = torch.as_tensor(train_fs.y, dtype=torch.float32)
    history = {"train_rmse": [], "val_rmse": [] if val_fs is not None else None}

    for _ in range(epoch_count):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for start in range(0, len(y), cfg.batch_size):
            batch = order[start:start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                x_tab[batch].to(device),
                x_skills[batch].to(device),
            )
            loss = loss_fn(pred, y[batch].to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_pred = predict(model, train_fs, device=device)
            train_rmse = float(np.sqrt(np.mean((train_pred - train_fs.y) ** 2)))
            history["train_rmse"].append(train_rmse)
            if val_fs is not None:
                val_pred = predict(model, val_fs, device=device)
                val_rmse = float(np.sqrt(np.mean((val_pred - val_fs.y) ** 2)))
                history["val_rmse"].append(val_rmse)
    return model, history


def predict(model, fs, device=None):
    """Return NumPy predictions for a FeatureSet."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()
    with torch.no_grad():
        pred = model(
            torch.as_tensor(fs.X_tab, dtype=torch.float32).to(device),
            torch.as_tensor(fs.X_skills, dtype=torch.float32).to(device),
        )
    return pred.detach().cpu().numpy().astype(np.float64)


def fit_mlp(cfg, train_fs, val_fs=None, seed=0, epochs=None, device=None):
    """Train the MLP on X_all and return model plus per-epoch RMSE history."""
    from piano.zoey.mlp_net import MLP

    seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = MLP(
        in_dim=train_fs.X_all.shape[1],
        hidden=cfg.hidden,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = torch.nn.MSELoss()
    epoch_count = cfg.epochs if epochs is None else epochs
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x_all = torch.as_tensor(train_fs.X_all, dtype=torch.float32)
    y = torch.as_tensor(train_fs.y, dtype=torch.float32)
    history = {"train_rmse": [], "val_rmse": [] if val_fs is not None else None}

    for _ in range(epoch_count):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for start in range(0, len(y), cfg.batch_size):
            batch = order[start:start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_all[batch].to(device))
            loss = loss_fn(pred, y[batch].to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_pred = predict_mlp_model(model, train_fs, device=device)
            history["train_rmse"].append(
                float(np.sqrt(np.mean((train_pred - train_fs.y) ** 2)))
            )
            if val_fs is not None:
                val_pred = predict_mlp_model(model, val_fs, device=device)
                history["val_rmse"].append(
                    float(np.sqrt(np.mean((val_pred - val_fs.y) ** 2)))
                )
    return model, history


def predict_mlp_model(model, fs, device=None):
    """Return MLP predictions for a FeatureSet using its X_all matrix."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(fs.X_all, dtype=torch.float32).to(device))
    return pred.detach().cpu().numpy().astype(np.float64)
