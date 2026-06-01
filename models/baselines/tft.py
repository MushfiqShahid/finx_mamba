"""models/baselines/tft.py — Temporal Fusion Transformer baseline wrapper."""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn


class TFTBaseline(nn.Module):
    """Simplified TFT-inspired baseline.

    A full TFT requires pytorch-forecasting's dataset format.
    This is a standalone PyTorch implementation of core TFT components:
    Variable Selection Network + Gated Residual Network + Multi-head Attention.
    """

    def __init__(
        self,
        num_features: int = 67,
        hidden_size: int = 128,
        attention_head_size: int = 4,
        dropout: float = 0.1,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons

        # Variable Selection Network (simplified)
        self.vsn_input = nn.Linear(num_features, hidden_size)
        self.vsn_weights = nn.Sequential(
            nn.Linear(hidden_size, num_features), nn.Softmax(dim=-1)
        )
        self.feature_proj = nn.Linear(num_features, hidden_size)

        # Gated Residual Network
        self.grn_fc1 = nn.Linear(hidden_size, hidden_size)
        self.grn_fc2 = nn.Linear(hidden_size, hidden_size)
        self.grn_gate = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Sigmoid())
        self.grn_norm = nn.LayerNorm(hidden_size)

        # LSTM Encoder
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True, num_layers=1)

        # Multi-head attention
        n_heads = max(1, hidden_size // attention_head_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(hidden_size)

        # Output
        self.output = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_horizons),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)

        # VSN: select variables
        vsn_emb = self.vsn_input(x_flat)           # (B*N, L, H)
        weights = self.vsn_weights(vsn_emb)         # (B*N, L, F)
        x_selected = (weights * x_flat)             # (B*N, L, F) — element-wise
        x_proj = self.feature_proj(x_selected)      # (B*N, L, H)

        # GRN
        h = torch.relu(self.grn_fc1(x_proj))
        h = self.grn_fc2(h)
        gate = self.grn_gate(x_proj)
        x_grn = self.grn_norm(gate * h + (1 - gate) * x_proj)

        # LSTM
        lstm_out, _ = self.lstm(x_grn)

        # Attention
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        attn_out = self.attn_norm(attn_out + lstm_out)

        # Output from last timestep
        final = attn_out[:, -1, :]
        pred = self.output(final)
        return pred.reshape(B, N, self.num_horizons)
