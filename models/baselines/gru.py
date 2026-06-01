"""models/baselines/gru.py — GRU baseline."""
from __future__ import annotations
import torch
import torch.nn as nn


class GRUBaseline(nn.Module):
    """2-layer GRU baseline."""

    def __init__(
        self,
        num_features: int = 67,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons

        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)
        out, _ = self.gru(x_flat)
        last = out[:, -1, :]
        pred = self.output(last)
        return pred.reshape(B, N, self.num_horizons)
