"""models/components/output_heads.py — Multi-horizon output prediction heads."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class MultiHorizonOutputHeads(nn.Module):
    """Separate MLP head per prediction horizon.

    Each head: Linear(H→H/2) → GELU → Dropout → Linear(H/2→1)

    Args:
        hidden_dim: Input feature dimension H.
        horizons: List of forecast horizons (default [1,5,10,21]).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        horizons: List[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if horizons is None:
            horizons = [1, 5, 10, 21]
        self.horizons = horizons
        self.num_heads = len(horizons)

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in horizons
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Fused representation (B, N, H).

        Returns:
            Predictions (B, N, K) where K = num_heads.
        """
        outputs = [head(x) for head in self.heads]  # K × (B, N, 1)
        return torch.cat(outputs, dim=-1)  # (B, N, K)
