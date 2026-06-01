"""models/baselines/lstm.py — LSTM baseline."""
from __future__ import annotations
import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    """2-layer LSTM baseline for multi-stock multi-horizon prediction."""

    def __init__(
        self,
        num_features: int = 67,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_stocks: int = 10,
        num_horizons: int = 4,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.output = nn.Linear(hidden_size * directions, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, L, F)
        Returns:
            (B, N, K)
        """
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)
        out, _ = self.lstm(x_flat)         # (B*N, L, H)
        last = out[:, -1, :]               # (B*N, H)
        pred = self.output(last)           # (B*N, K)
        return pred.reshape(B, N, self.num_horizons)
