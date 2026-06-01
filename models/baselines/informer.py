"""models/baselines/informer.py — Simplified Informer baseline.

Adapted from Zhou et al. 2021 (Informer). Uses ProbSparse attention
approximation via top-k query selection.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbSparseAttention(nn.Module):
    """Simplified ProbSparse self-attention (Informer)."""

    def __init__(self, d_model: int, n_heads: int, factor: int = 5) -> None:
        super().__init__()
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.factor = factor
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        Q = self.q_proj(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)

        # Sample top-u queries (ProbSparse approximation)
        u = max(1, int(self.factor * math.log(L + 1)))
        u = min(u, L)

        # Compute M(qi, K) = max(q_i*K^T) - mean(q_i*K^T)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_k)  # (B, H, L, L)
        M = scores.max(dim=-1).values - scores.mean(dim=-1)  # (B, H, L)
        _, top_idx = M.topk(u, dim=-1)  # (B, H, u)

        # Gather top queries
        Q_top = Q.gather(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k))
        scores_top = torch.matmul(Q_top, K.transpose(-1, -2)) / math.sqrt(self.d_k)
        attn_top = F.softmax(scores_top, dim=-1)

        # Context initialized to mean of values
        V_mean = V.mean(dim=2, keepdim=True).expand_as(V)
        context = V_mean.clone()

        # Update top-u positions
        updated = torch.matmul(attn_top, V)  # (B, H, u, d_k)
        context.scatter_(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_k), updated)

        out = context.transpose(1, 2).reshape(B, L, D)
        return self.out_proj(out)


class InformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, factor: int, dropout: float) -> None:
        super().__init__()
        self.attn = ProbSparseAttention(d_model, n_heads, factor)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop(self.attn(x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class InformerBaseline(nn.Module):
    """Informer encoder baseline."""

    def __init__(
        self,
        num_features: int = 67,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 2,
        d_layers: int = 1,
        factor: int = 5,
        dropout: float = 0.1,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        d_ff = d_model * 4

        self.input_proj = nn.Linear(num_features, d_model)
        self.encoder = nn.ModuleList([
            InformerLayer(d_model, n_heads, d_ff, factor, dropout)
            for _ in range(e_layers)
        ])
        self.output = nn.Linear(d_model, num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)
        x_emb = self.input_proj(x_flat)
        for layer in self.encoder:
            x_emb = layer(x_emb)
        pooled = x_emb.mean(dim=1)
        pred = self.output(pooled)
        return pred.reshape(B, N, self.num_horizons)
