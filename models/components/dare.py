"""models/components/dare.py — Dynamic Adjacency Re-Estimation (DARE) Layer.

Novel contribution: learns inter-stock graph topology per-batch via
low-rank bilinear sparsemax attention conditioned on volatility regime.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from entmax import sparsemax as _entmax_sparsemax
    SPARSEMAX_AVAILABLE = True
except ImportError:
    SPARSEMAX_AVAILABLE = False


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax (Martins & Astudillo, 2016).

    A drop-in, fully-differentiable pure-PyTorch implementation used when the
    optional `entmax` package is unavailable, so the sparse-adjacency novelty of
    DARE (weak edges set to *exactly* zero) holds on any platform. Falls back to
    the optimised `entmax` kernel when present.
    """
    if SPARSEMAX_AVAILABLE:
        return _entmax_sparsemax(z, dim=dim)

    z = z.transpose(dim, -1)
    z_sorted, _ = torch.sort(z, descending=True, dim=-1)
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    z_cumsum = z_sorted.cumsum(dim=-1)
    support = (1 + k * z_sorted) > z_cumsum
    k_support = support.to(z.dtype).sum(dim=-1, keepdim=True)
    # tau = (cumsum at the support boundary - 1) / k_support
    idx = (k_support.long() - 1).clamp(min=0)
    tau = (z_cumsum.gather(-1, idx) - 1) / k_support.clamp(min=1)
    out = torch.clamp(z - tau, min=0)
    return out.transpose(dim, -1)


class DynamicAdjacencyReEstimation(nn.Module):
    """Dynamic Adjacency Re-Estimation (DARE) Layer.

    Estimates a dynamic graph adjacency per batch using:
    1. Mean-pooled node representations.
    2. Volatility-regime conditioning.
    3. Low-rank bilinear scoring (rank r).
    4. Sparsemax normalization for sparse, interpretable weights.
    5. Multi-head attention (4 heads).
    6. Graph message passing (2 layers).

    Args:
        hidden_dim: Node feature dimension H.
        graph_hidden_dim: Graph output dimension H_g.
        num_heads: Number of attention heads.
        attention_rank: Rank r for low-rank bilinear projection.
        num_layers: Number of graph message passing layers.
        dropout: Dropout probability.
        use_sparsemax: Whether to use sparsemax (else softmax).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 64,
        num_heads: int = 4,
        attention_rank: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_sparsemax: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.graph_hidden_dim = graph_hidden_dim
        self.num_heads = num_heads
        self.attention_rank = attention_rank
        self.num_layers = num_layers
        self.use_sparsemax = use_sparsemax  # pure-torch sparsemax always available

        if use_sparsemax and not SPARSEMAX_AVAILABLE:
            from loguru import logger
            logger.info("entmax not installed; using built-in pure-PyTorch sparsemax in DARE.")

        # Volatility regime conditioning (last 5 timesteps of realized vol feature)
        # Feature index for hv_30 (realized volatility) in FEATURE_COLUMNS is 47
        self.vol_proj = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
        )

        # Node conditioning: concat(node_repr, vol_feat) → H
        self.node_cond_proj = nn.Linear(hidden_dim + 16, hidden_dim)

        # Multi-head low-rank bilinear Q, K projections
        self.W_q = nn.ModuleList([
            nn.Linear(hidden_dim, attention_rank, bias=False)
            for _ in range(num_heads)
        ])
        self.W_k = nn.ModuleList([
            nn.Linear(hidden_dim, attention_rank, bias=False)
            for _ in range(num_heads)
        ])

        # Per-head graph hidden projection
        self.head_proj = nn.ModuleList([
            nn.Linear(hidden_dim, graph_hidden_dim)
            for _ in range(num_heads)
        ])

        # Combine multi-head outputs
        self.head_combine = nn.Linear(num_heads * graph_hidden_dim, graph_hidden_dim)

        # Graph message passing layers
        self.msg_weights = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(num_layers)
        ])

        # Final projection from H to H_g
        self.output_proj = nn.Linear(hidden_dim, graph_hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self._attention_maps: list = []  # for XAI extraction

    def forward(
        self,
        x: torch.Tensor,
        vol_features: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input of shape (B, N, L, H).
            vol_features: Realized volatility, shape (B, N, 5).
                          If None, uses last 5 timesteps of the hidden state.

        Returns:
            z_graph: Graph-aggregated node features (B, N, H_g).
            A_mean: Mean attention adjacency matrix (B, N, N).
        """
        B, N, L, H = x.shape

        # Node representation: mean over L
        node_repr = x.mean(dim=2)  # (B, N, H)

        # Volatility regime conditioning
        if vol_features is None:
            # Use last 5 timestep mean of node features as proxy
            vol_proxy = x[:, :, -5:, :].mean(dim=-1)  # (B, N, 5)
            # Project to 16-dim
            vol_cond = self.vol_proj(vol_proxy)  # (B, N, 16)
        else:
            vol_cond = self.vol_proj(vol_features.float())  # (B, N, 16)

        # Condition node representations
        node_cond = torch.cat([node_repr, vol_cond], dim=-1)  # (B, N, H+16)
        node_cond = self.node_cond_proj(node_cond)  # (B, N, H)

        # Multi-head low-rank bilinear attention
        attention_maps = []
        head_outputs = []

        for h_idx in range(self.num_heads):
            Q = self.W_q[h_idx](node_cond)  # (B, N, r)
            K = self.W_k[h_idx](node_cond)  # (B, N, r)
            scale = self.attention_rank ** -0.5
            A_raw = torch.bmm(Q, K.transpose(-1, -2)) * scale  # (B, N, N)

            if self.use_sparsemax:
                A = sparsemax(A_raw, dim=-1)  # (B, N, N)
            else:
                A = F.softmax(A_raw, dim=-1)

            attention_maps.append(A)

            # Graph aggregation for this head
            # Project node features to H_g
            node_h = self.head_proj[h_idx](node_cond)  # (B, N, H_g)
            agg = torch.bmm(A, node_h)  # (B, N, H_g)
            head_outputs.append(agg)

        # Stack attention maps: (B, num_heads, N, N)
        A_stacked = torch.stack(attention_maps, dim=1)
        self._attention_maps = [A_stacked.detach()]

        # Mean adjacency for downstream use
        A_mean = A_stacked.mean(dim=1)  # (B, N, N)

        # Combine multi-head outputs: (B, N, num_heads*H_g) → (B, N, H_g)
        combined = torch.cat(head_outputs, dim=-1)  # (B, N, num_heads*H_g)
        z_combined = self.head_combine(combined)  # (B, N, H_g)

        # Graph message passing (2 layers) on node_cond
        x_node = node_cond  # (B, N, H)
        for l_idx in range(self.num_layers):
            msg = torch.bmm(A_mean, x_node)  # (B, N, H)
            msg = self.msg_weights[l_idx](msg)  # (B, N, H)
            x_node = self.layer_norms[l_idx](x_node + F.relu(msg))

        # Project to H_g
        z_graph = self.output_proj(x_node)  # (B, N, H_g)
        z_graph = self.dropout(z_graph)

        return z_graph, A_mean

    def get_attention_maps(self) -> torch.Tensor | None:
        """Return cached attention maps from last forward pass."""
        if self._attention_maps:
            return self._attention_maps[-1]
        return None
