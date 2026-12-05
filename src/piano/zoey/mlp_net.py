"""Feedforward multilayer perceptron for all standardized features."""

from dataclasses import dataclass
import json

import torch
from torch import nn

from piano.config import ARTIFACT_DIR


@dataclass
class MLPConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100
    hidden: tuple = (64, 32)
    dropout: float = 0.1


class MLP(nn.Module):
    """Fully connected predictor over standardized tabular and skill features."""

    def __init__(self, in_dim, hidden=(64, 32), dropout=0.1):
        super().__init__()
        if in_dim <= 0 or any(width <= 0 for width in hidden):
            raise ValueError("MLP input and hidden dimensions must be positive")
        layers = []
        width = in_dim
        for hidden_width in hidden:
            layers.extend([
                nn.Linear(width, hidden_width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            width = hidden_width
        layers.extend([nn.Linear(width, 1), nn.Sigmoid()])
        self.network = nn.Sequential(*layers)

    def forward(self, x_all):
        """Return predictions in (0, 1) with shape (batch,)."""
        if x_all.ndim != 2:
            raise ValueError("x_all must have shape (batch, n_features)")
        return self.network(x_all).squeeze(1)


def load_selected_mlp_config() -> MLPConfig:
    """Load selected MLP hyperparameters, or return defaults before tuning."""
    path = ARTIFACT_DIR / "zoey" / "selected_mlp.json"
    if not path.exists():
        return MLPConfig()
    values = json.loads(path.read_text(encoding="utf-8"))
    allowed = {"lr", "weight_decay", "batch_size", "epochs", "hidden", "dropout"}
    values = {key: value for key, value in values.items() if key in allowed}
    if "hidden" in values:
        values["hidden"] = tuple(values["hidden"])
    return MLPConfig(**values)


def count_params(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def neural_model_parameter_counts(cnn_cfg=None, mlp_cfg=None, tab_dim=5, n_skills=10) -> dict:
    """Return parameter counts for configured CNN and MLP architectures."""
    from piano.zoey.piano_net import CNNConfig, PianoNet

    cnn_cfg = cnn_cfg or CNNConfig()
    mlp_cfg = mlp_cfg or MLPConfig()
    cnn = PianoNet(cnn_cfg, tab_dim=tab_dim, n_skills=n_skills)
    mlp = MLP(in_dim=tab_dim + n_skills, hidden=mlp_cfg.hidden, dropout=mlp_cfg.dropout)
    return {"cnn": count_params(cnn), "mlp": count_params(mlp)}
