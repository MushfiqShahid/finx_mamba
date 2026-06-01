"""models/baselines/transformer.py — Vanilla Transformer baseline."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class VanillaTransformer(nn.Module):
    """Vanilla Transformer encoder baseline for multi-horizon prediction."""

    def __init__(
        self,
        num_features: int = 67,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_stocks: int = 10,
        num_horizons: int = 4,
        max_seq_len: int = 200,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        self.d_model = d_model

        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_enc = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)
        x_emb = self.input_proj(x_flat)
        pos = self.pos_enc(torch.arange(L, device=x.device)).unsqueeze(0)
        x_emb = x_emb + pos
        enc = self.transformer(x_emb)  # (B*N, L, d_model)
        pooled = enc.mean(dim=1)       # (B*N, d_model)
        pred = self.output(pooled)
        return pred.reshape(B, N, self.num_horizons)
