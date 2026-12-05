# STAND-IN Zoey CNN implementation.
"""Zoey CNN configuration, dense branch, and combining network."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import torch
from torch import nn

from piano.config import ARTIFACT_DIR
from piano.hussain.conv_branch import ConvBranch


@dataclass
class CNNConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100
    dense_hidden: tuple = (64, 32)
    dense_dropout: float = 0.1
    head_hidden: int = 32
    conv_n_filters: int = 16
    conv_kernel_size: int = 3
    conv_out_dim: int = 32
    conv_dropout: float = 0.1


def load_selected_cnn_config() -> CNNConfig:
    """Load CNN selection plus optional Hussain convolution overrides."""
    cfg = CNNConfig()
    zoey_path = ARTIFACT_DIR / "zoey" / "selected_cnn.json"
    hussain_path = ARTIFACT_DIR / "hussain" / "selected_conv.json"
    values = {}
    for path in (zoey_path, hussain_path):
        if path.exists():
            values.update(json.loads(path.read_text(encoding="utf-8")))

    allowed = {
        "lr", "weight_decay", "batch_size", "epochs", "dense_hidden",
        "dense_dropout", "head_hidden", "conv_n_filters", "conv_kernel_size",
        "conv_out_dim", "conv_dropout",
    }
    values = {key: value for key, value in values.items() if key in allowed}
    if "dense_hidden" in values:
        values["dense_hidden"] = tuple(values["dense_hidden"])
    return CNNConfig(**{key: value for key, value in values.items() if key in vars(cfg)})


class DenseBranch(nn.Module):
    def __init__(self, in_dim, hidden=(64, 32), dropout=0.1):
        super().__init__()
        layers = []
        previous = in_dim
        for width in hidden:
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        self.network = nn.Sequential(*layers)
        self.out_dim = previous

    def forward(self, x):
        return self.network(x)


class PianoNet(nn.Module):
    def __init__(self, cfg: CNNConfig, tab_dim, n_skills=10):
        super().__init__()
        self.conv_branch = ConvBranch(
            n_skills=n_skills,
            n_filters=cfg.conv_n_filters,
            kernel_size=cfg.conv_kernel_size,
            out_dim=cfg.conv_out_dim,
            dropout=cfg.conv_dropout,
        )
        self.dense_branch = DenseBranch(
            tab_dim,
            hidden=cfg.dense_hidden,
            dropout=cfg.dense_dropout,
        )
        combined_dim = cfg.conv_out_dim + self.dense_branch.out_dim
        self.combining = nn.Sequential(
            nn.Linear(combined_dim, cfg.head_hidden),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_tab, x_skills):
        conv_features = self.conv_branch(x_skills)
        dense_features = self.dense_branch(x_tab)
        combined = torch.cat([dense_features, conv_features], dim=1)
        return self.combining(combined).squeeze(1)
