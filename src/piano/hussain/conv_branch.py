# STAND-IN conv branch (written by Zoey). Replace with Hussain's; must pass tests/contract/test_hussain_contract.py
"""One-dimensional convolutional branch stand-in."""

import torch
from torch import nn


class ConvBranch(nn.Module):
    out_dim: int

    def __init__(
        self,
        n_skills=10,
        n_filters=16,
        kernel_size=3,
        out_dim=32,
        dropout=0.1,
    ):
        super().__init__()
        if n_skills <= 0 or n_filters <= 0 or kernel_size <= 0 or out_dim <= 0:
            raise ValueError("ConvBranch dimensions must be positive")
        self.out_dim = int(out_dim)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=n_filters,
            kernel_size=kernel_size,
            padding="same",
        )
        self.activation = nn.ReLU()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(n_filters * n_skills, out_dim)
        self.output_activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_skills):
        """Map positional skill columns to a fixed-size representation."""
        if x_skills.ndim != 2:
            raise ValueError("x_skills must have shape (batch, n_skills)")
        x = x_skills.unsqueeze(1)
        x = self.activation(self.conv(x))
        x = self.flatten(x)
        x = self.output_activation(self.linear(x))
        return self.dropout(x)
