# STAND-IN API scaffold (written by Zoey).
"""Zoey CNN configuration and network API."""

from dataclasses import dataclass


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
    raise NotImplementedError
