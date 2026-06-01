"""models/components/mamba_block.py — Graph-Conditioned Selective State-Space (Mamba) block.

This module implements the third core novelty of MS-DGSTMamba-XAI: a **selective
state-space model whose input-dependent transition parameters (Delta, B, C) are
modulated by the dynamic inter-stock graph context** produced by the DARE module.

Unlike a vanilla Mamba block (which conditions (Delta, B, C) only on the per-token
features), here the DARE graph aggregation z_graph(t) is broadcast into the
parameter generators so that cross-stock relational structure directly shapes the
temporal selective scan:

    Delta_i = softplus( W_dt @ ( x_i + g(z_graph_i) ) + b_dt )
    B_i     = W_B  @ ( x_i + g(z_graph_i) )
    C_i     = W_C  @ ( x_i + g(z_graph_i) )

while the signal that is actually filtered by the SSM remains the temporal
embedding x_i. The recurrence is the standard discretised linear SSM

    h_t = exp(Delta_t * A) h_{t-1} + (Delta_t * B_t) x_t
    y_t = C_t h_t + D x_t

with A = -exp(A_log) (diagonal, strictly negative — guarantees stability). This is
a faithful, fully-differentiable selective scan implemented in pure PyTorch so the
contribution is genuine on CPU and GPU alike (the optional CUDA `mamba-ssm` kernel
does not support arbitrary graph-conditioned parameters and is therefore not used
for the conditioned pathway).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(d_model: int) -> nn.Module:
    """RMSNorm when available (torch>=2.4), else LayerNorm."""
    if hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(d_model)
    return nn.LayerNorm(d_model)


class SelectiveSSM(nn.Module):
    """A single selective state-space layer with optional graph conditioning.

    Args:
        d_model: Model/feature dimension H.
        d_state: SSM latent state size (N in the Mamba paper).
        d_conv: Depthwise causal convolution kernel width.
        expand: Inner expansion factor (d_inner = expand * d_model).
        cond_dim: Dimension of the external (graph) conditioning vector. 0 disables.
        dropout: Dropout applied to the output projection.
    """

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        cond_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        d_inner = d_model * expand
        self.d_inner = d_inner
        self.cond_dim = cond_dim

        # Input projection -> (signal path x, gate path z)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)

        # Depthwise causal convolution over the sequence on the signal path
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True,
        )
        self.act = nn.SiLU()

        # Parameter generators: produce input-dependent B, C (each d_state) and dt.
        self.x_proj = nn.Linear(d_inner, 2 * d_state, bias=False)   # -> [B_mat | C_mat]
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)       # -> dt (before softplus)
        # Initialise dt bias so initial timescales are O(1) (Mamba convention).
        with torch.no_grad():
            self.dt_proj.bias.uniform_(-0.1, 0.1)

        # Graph-context projection feeding the *parameter generators* only.
        if cond_dim > 0:
            self.cond_proj = nn.Linear(cond_dim, d_inner, bias=True)
        else:
            self.cond_proj = None

        # State matrix A (diagonal), stored as log for stability: A = -exp(A_log).
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))          # (d_inner, d_state)
        self.D = nn.Parameter(torch.ones(d_inner))        # skip connection (d_inner,)

        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:    (BN, L, d_model) temporal embedding for each stock sequence.
            cond: (BN, L, cond_dim) broadcast graph context, or None.
        Returns:
            (BN, L, d_model)
        """
        BN, L, _ = x.shape

        xz = self.in_proj(x)                              # (BN, L, 2*d_inner)
        x_sig, z = xz.chunk(2, dim=-1)                    # each (BN, L, d_inner)

        # Causal depthwise conv on the signal path.
        x_c = self.conv1d(x_sig.transpose(1, 2))[..., :L]  # (BN, d_inner, L)
        x_c = self.act(x_c).transpose(1, 2)                # (BN, L, d_inner)

        # Features feeding the parameter generators (graph-conditioned).
        feat = x_c
        if self.cond_proj is not None and cond is not None:
            feat = feat + self.cond_proj(cond)             # inject A(t) graph context

        BC = self.x_proj(feat)                             # (BN, L, 2*d_state)
        B_mat, C_mat = BC.split([self.d_state, self.d_state], dim=-1)  # (BN, L, d_state)
        dt = F.softplus(self.dt_proj(feat))                # (BN, L, d_inner) > 0

        A = -torch.exp(self.A_log.float())                 # (d_inner, d_state)

        # Sequential selective scan over time (linear-time recurrence).
        # Memory-efficient: discretise per timestep inside the loop instead of
        # materialising the full (BN, L, d_inner, d_state) tensors at once.
        h = torch.zeros(BN, self.d_inner, self.d_state, device=x.device, dtype=x_c.dtype)
        ys = []
        for t in range(L):
            dt_t = dt[:, t]                                 # (BN, d_inner)
            dA_t = torch.exp(dt_t.unsqueeze(-1) * A)        # (BN, d_inner, d_state)
            dBx_t = (dt_t * x_c[:, t]).unsqueeze(-1) * B_mat[:, t].unsqueeze(1)  # (BN, d_inner, d_state)
            h = dA_t * h + dBx_t                            # (BN, d_inner, d_state)
            y_t = torch.einsum("bdn,bn->bd", h, C_mat[:, t])  # (BN, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)                          # (BN, L, d_inner)

        y = y + x_c * self.D                               # skip connection
        y = y * self.act(z)                                # selective gating
        y = self.out_proj(y)                               # (BN, L, d_model)
        return self.dropout(y)


class ConditionedMambaBlock(nn.Module):
    """Stack of graph-conditioned selective-SSM layers.

    The DARE graph aggregation ``z_graph`` (B, N, H_g) is projected to the model
    dimension, broadcast across the lookback window, and supplied as the
    conditioning signal to every SelectiveSSM layer (modulating Delta, B, C).
    """

    def __init__(
        self,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_blocks: int = 2,
        graph_hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.graph_hidden_dim = graph_hidden_dim

        self.blocks = nn.ModuleList([
            SelectiveSSM(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                cond_dim=graph_hidden_dim,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ])
        self.norms = nn.ModuleList([_norm(d_model) for _ in range(num_blocks)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, z_graph: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       (B, N, L, H) temporal embeddings.
            z_graph: (B, N, H_g) per-stock graph context from DARE.
        Returns:
            (B, N, L, H)
        """
        B, N, L, H = x.shape
        x_flat = x.reshape(B * N, L, H)
        # Broadcast the (per-stock) graph context across the lookback window.
        cond = z_graph.reshape(B * N, 1, self.graph_hidden_dim).expand(B * N, L, self.graph_hidden_dim)

        for block, norm in zip(self.blocks, self.norms):
            residual = x_flat
            out = block(norm(x_flat), cond=cond)   # pre-norm
            x_flat = residual + out

        x_flat = self.dropout(x_flat)
        return x_flat.reshape(B, N, L, H)
