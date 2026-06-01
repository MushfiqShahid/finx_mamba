"""models/baselines/nhits.py — N-HiTS baseline (standalone PyTorch implementation).

Implements the core N-HiTS architecture from Challu et al. 2023
without requiring the neuralforecast library for standalone use.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class NHiTSBlock(nn.Module):
    """Single N-HiTS block with multi-rate input pooling."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        mlp_units: List[int],
        pooling_kernel: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pooling_kernel = pooling_kernel

        # Input: pooled sequence
        pooled_size = input_size // pooling_kernel + input_size % pooling_kernel

        layers = []
        prev = pooled_size
        for units in mlp_units:
            layers += [nn.Linear(prev, units), nn.ReLU(), nn.Dropout(dropout)]
            prev = units

        self.mlp = nn.Sequential(*layers)
        self.backcast_proj = nn.Linear(prev, input_size)
        self.forecast_proj = nn.Linear(prev, output_size)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: (B, input_size)

        Returns:
            (backcast, forecast)
        """
        if self.pooling_kernel > 1:
            x_pool = F.avg_pool1d(
                x.unsqueeze(1),
                kernel_size=self.pooling_kernel,
                stride=self.pooling_kernel,
                padding=0,
            ).squeeze(1)
        else:
            x_pool = x

        h = self.mlp(x_pool)
        backcast = self.backcast_proj(h)
        forecast = self.forecast_proj(h)
        return backcast, forecast


class NHiTSStack(nn.Module):
    """N-HiTS stack with multiple blocks."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        n_blocks: int,
        mlp_units: List[int],
        pooling_kernel: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            NHiTSBlock(input_size, output_size, mlp_units, pooling_kernel, dropout)
            for _ in range(n_blocks)
        ])

    def forward(self, x: torch.Tensor) -> tuple:
        residual = x
        total_forecast = torch.zeros(x.shape[0], self.blocks[0].forecast_proj.out_features, device=x.device)
        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            total_forecast = total_forecast + forecast
        return residual, total_forecast


class NHiTSBaseline(nn.Module):
    """N-HiTS baseline for multi-stock multi-horizon prediction.

    Config from paper: stacks=3, blocks=[1,1,1], mlp_units=[[512,512]]*3
    """

    def __init__(
        self,
        num_features: int = 67,
        lookback: int = 60,
        num_horizons: int = 4,
        num_stocks: int = 10,
        n_stacks: int = 3,
        n_blocks_per_stack: List[int] = None,
        mlp_units_per_stack: List[List[int]] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        self.lookback = lookback

        if n_blocks_per_stack is None:
            n_blocks_per_stack = [1, 1, 1]
        if mlp_units_per_stack is None:
            mlp_units_per_stack = [[512, 512], [512, 512], [512, 512]]

        # Flatten features: (N, L, F) → (L*F) — too large; project first
        flat_dim = min(lookback * num_features, 512)
        self.input_proj = nn.Linear(lookback * num_features, flat_dim)

        # Pooling kernels: exponential for each stack
        pooling_kernels = [2 ** i for i in range(n_stacks)]

        self.stacks = nn.ModuleList([
            NHiTSStack(
                input_size=flat_dim,
                output_size=num_horizons,
                n_blocks=n_blocks_per_stack[i % len(n_blocks_per_stack)],
                mlp_units=mlp_units_per_stack[i % len(mlp_units_per_stack)],
                pooling_kernel=pooling_kernels[i],
                dropout=dropout,
            )
            for i in range(n_stacks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L * F)

        # Project to flat_dim
        x_proj = self.input_proj(x_flat)

        residual = x_proj
        total_forecast = torch.zeros(B * N, self.num_horizons, device=x.device)

        for stack in self.stacks:
            residual, forecast = stack(residual)
            total_forecast = total_forecast + forecast

        return total_forecast.reshape(B, N, self.num_horizons)
