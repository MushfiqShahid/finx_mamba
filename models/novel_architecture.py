"""models/novel_architecture.py — MS-DGSTMamba-XAI Main Model.

MS-DGSTMamba is the first architecture to unify selective state-space sequence
modeling (Mamba) with a learnable dynamic graph attention module that
re-estimates inter-stock dependencies at every forward pass, gated by a
wavelet-decomposed multi-scale feature pyramid, and instrumented with a
dual-pathway explainability layer combining integrated gradients (temporal)
and graph attention rollout (relational).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components.dare import DynamicAdjacencyReEstimation
from models.components.mamba_block import ConditionedMambaBlock
from models.components.output_heads import MultiHorizonOutputHeads
from models.components.wgmsp import WaveletGatedMultiScalePyramid


# Index of the HV_30 (realised volatility) feature in FEATURE_COLUMNS, derived
# dynamically so it can never drift out of sync with feature_engineering.py.
# (The original code hard-coded 47, which actually pointed at
# `rolling_corr_index_30` — the volatility conditioning of DARE was reading the
# wrong feature entirely.)
try:
    from utils.feature_engineering import FEATURE_COLUMNS as _FEATURE_COLUMNS
    HV30_FEATURE_IDX = _FEATURE_COLUMNS.index("hv_30")
except Exception:  # pragma: no cover - defensive fallback
    HV30_FEATURE_IDX = 32


class MSDGSTMambaXAI(nn.Module):
    """MS-DGSTMamba-XAI: Multi-Scale Dynamic Graph Spatio-Temporal Mamba with XAI.

    Architecture pipeline:
      Input (B, N, L, F)
        → Input Embedding (F→H, LayerNorm, Dropout, Learnable Pos Enc)
        → WGMSP (Wavelet-Gated Multi-Scale Pyramid)
        → DARE (Dynamic Adjacency Re-Estimation)
        → Conditioned Mamba Blocks (cross-stock context)
        → Adaptive Cross-Component Gating (temporal + graph fusion)
        → Multi-Horizon Output Heads (K=4 horizons)
      Output (B, N, K)

    Args:
        num_stocks: Number of stocks N (default 10).
        seq_len: Lookback sequence length L (default 60).
        num_features: Input feature dimension F (default 67).
        hidden_dim: Hidden dimension H (default 128).
        graph_hidden_dim: Graph dimension H_g (default 64).
        num_attention_heads: DARE attention heads (default 4).
        attention_rank: DARE bilinear rank r (default 16).
        num_graph_layers: DARE message passing layers (default 2).
        wavelet_levels: WGMSP DWT levels (default 4).
        wavelet_type: Wavelet family (default 'db4').
        wavelet_mode: Signal extension mode (default 'symmetric').
        mamba_d_state: Mamba state dimension (default 16).
        mamba_d_conv: Mamba conv kernel size (default 4).
        mamba_expand: Mamba expansion factor (default 2).
        num_mamba_blocks: Stacked Mamba blocks (default 2).
        horizons: Prediction horizons (default [1,5,10,21]).
        dropout: Default dropout (default 0.1).
        dropout_fusion: Fusion layer dropout (default 0.15).
    """

    def __init__(
        self,
        num_stocks: int = 10,
        seq_len: int = 60,
        num_features: int = 67,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 64,
        num_attention_heads: int = 4,
        attention_rank: int = 16,
        num_graph_layers: int = 2,
        wavelet_levels: int = 4,
        wavelet_type: str = "db4",
        wavelet_mode: str = "symmetric",
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        num_mamba_blocks: int = 2,
        horizons: Optional[List[int]] = None,
        dropout: float = 0.1,
        dropout_fusion: float = 0.15,
        use_sparsemax: bool = True,
        use_wgmsp: bool = True,
        use_dare: bool = True,
        use_mamba: bool = True,
    ) -> None:
        super().__init__()

        self.num_stocks = num_stocks
        self.seq_len = seq_len
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.graph_hidden_dim = graph_hidden_dim
        self.horizons = horizons if horizons is not None else [1, 5, 10, 21]
        # Ablation switches — when False the component is bypassed so its
        # marginal contribution can be measured (Tables 11-14 / Figs 39-42).
        self.use_wgmsp = use_wgmsp
        self.use_dare = use_dare
        self.use_mamba = use_mamba

        # ------------------------------------------------------------------
        # Component 1: Input Embedding
        # ------------------------------------------------------------------
        self.input_proj = nn.Linear(num_features, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        # Learnable positional encoding (not sinusoidal)
        self.pos_embedding = nn.Parameter(torch.randn(seq_len, hidden_dim) * 0.01)

        # ------------------------------------------------------------------
        # Component 2: Wavelet-Gated Multi-Scale Pyramid
        # ------------------------------------------------------------------
        self.wgmsp = WaveletGatedMultiScalePyramid(
            hidden_dim=hidden_dim,
            levels=wavelet_levels,
            wavelet=wavelet_type,
            mode=wavelet_mode,
            dropout=dropout,
        )

        # ------------------------------------------------------------------
        # Component 3: Dynamic Adjacency Re-Estimation (DARE)
        # ------------------------------------------------------------------
        self.dare = DynamicAdjacencyReEstimation(
            hidden_dim=hidden_dim,
            graph_hidden_dim=graph_hidden_dim,
            num_heads=num_attention_heads,
            attention_rank=attention_rank,
            num_layers=num_graph_layers,
            dropout=dropout,
            use_sparsemax=use_sparsemax,
        )

        # ------------------------------------------------------------------
        # Component 4: Selective State-Space Temporal Block (Mamba-based)
        # ------------------------------------------------------------------
        self.mamba = ConditionedMambaBlock(
            d_model=hidden_dim,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            num_blocks=num_mamba_blocks,
            graph_hidden_dim=graph_hidden_dim,
            dropout=dropout,
        )

        # ------------------------------------------------------------------
        # Component 5: Adaptive Cross-Component Gating
        # ------------------------------------------------------------------
        self.graph_repr_proj = nn.Linear(graph_hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.fusion_dropout = nn.Dropout(dropout_fusion)

        # ------------------------------------------------------------------
        # Component 6: Multi-Horizon Output Heads
        # ------------------------------------------------------------------
        self.output_heads = MultiHorizonOutputHeads(
            hidden_dim=hidden_dim,
            horizons=self.horizons,
            dropout=dropout,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with sensible defaults."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _extract_vol_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract last 5 timesteps of realized volatility (HV_30).

        Args:
            x: Raw input (B, N, L, F).

        Returns:
            vol_features: (B, N, 5).
        """
        # HV_30 is at index 47 in the raw features
        # But x at this point is already embedded; we pass original x
        return x[:, :, -5:, HV30_FEATURE_IDX]  # (B, N, 5)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict]:
        """Forward pass.

        Args:
            x: Input tensor (B, N, L, F).
            return_attention: If True, return attention maps for XAI.

        Returns:
            If return_attention=False: predictions (B, N, K).
            If return_attention=True: (predictions, extras_dict).
        """
        B, N, L, F = x.shape

        # Extract volatility features from raw input before embedding
        vol_features = x[:, :, -5:, min(HV30_FEATURE_IDX, F - 1)]  # (B, N, 5)

        # --- Component 1: Input Embedding ---
        x_emb = self.input_proj(x)          # (B, N, L, H)
        x_emb = self.input_norm(x_emb)
        # Add learnable positional encoding
        pos = self.pos_embedding.unsqueeze(0).unsqueeze(0)  # (1, 1, L, H)
        x_emb = x_emb + pos
        x_emb = self.input_dropout(x_emb)

        # --- Component 2: WGMSP (bypassable) ---
        x_wavelet = self.wgmsp(x_emb) if self.use_wgmsp else x_emb  # (B, N, L, H)

        # --- Component 3: DARE (bypassable) ---
        if self.use_dare:
            z_graph, A_mean = self.dare(x_wavelet, vol_features)  # (B, N, H_g), (B, N, N)
        else:
            z_graph = x_wavelet.new_zeros(B, N, self.graph_hidden_dim)
            A_mean = x_wavelet.new_full((B, N, N), 1.0 / N)

        # --- Component 4: Mamba (bypassable) ---
        if self.use_mamba:
            x_temporal = self.mamba(x_wavelet, z_graph)  # (B, N, L, H)
        else:
            x_temporal = x_wavelet

        # --- Component 5: Adaptive Cross-Component Gating ---
        temporal_repr = x_temporal[:, :, -1, :]          # (B, N, H) — last timestep
        graph_repr = self.graph_repr_proj(z_graph)        # (B, N, H)
        fusion_input = torch.cat([temporal_repr, graph_repr], dim=-1)  # (B, N, 2H)
        gate = torch.sigmoid(self.gate_proj(fusion_input))  # (B, N, H)
        fused = gate * temporal_repr + (1 - gate) * graph_repr  # (B, N, H)
        fused = self.fusion_norm(fused)
        fused = self.fusion_dropout(fused)

        # --- Component 6: Multi-Horizon Output Heads ---
        predictions = self.output_heads(fused)  # (B, N, K)

        if return_attention:
            attention_maps = self.dare.get_attention_maps()
            extras = {
                "attention_maps": attention_maps,  # (B, num_heads, N, N)
                "adjacency": A_mean,               # (B, N, N)
                "temporal_repr": temporal_repr,
                "graph_repr": graph_repr,
                "fused": fused,
            }
            return predictions, extras

        return predictions

    def get_attention_maps(self, x: torch.Tensor) -> Dict:
        """Run forward pass and return all attention/attribution intermediates.

        Args:
            x: Input tensor (B, N, L, F).

        Returns:
            Dict with attention maps and intermediate representations.
        """
        _, extras = self.forward(x, return_attention=True)
        return extras

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: dict, device: torch.device | None = None) -> MSDGSTMambaXAI:
    """Factory function to build the proposed model from config.

    Args:
        config: Full config dict (from config.yaml).
        device: Target device.

    Returns:
        MSDGSTMambaXAI model on device.
    """
    m = config.get("model", {})
    mamba_cfg = m.get("mamba", {})
    wavelet_cfg = m.get("wavelet", {})
    dropout_cfg = m.get("dropout", {})
    seq_cfg = config.get("sequence", {})
    stock_cfg = config.get("stocks", {})
    feat_cfg = config.get("features", {})

    model = MSDGSTMambaXAI(
        num_stocks=stock_cfg.get("num_stocks", 10),
        seq_len=seq_cfg.get("lookback", 60),
        num_features=feat_cfg.get("total_features", 67),
        hidden_dim=m.get("hidden_dim", 128),
        graph_hidden_dim=m.get("graph_hidden_dim", 64),
        num_attention_heads=m.get("num_attention_heads", 4),
        attention_rank=m.get("attention_rank", 16),
        num_graph_layers=m.get("num_graph_layers", 2),
        wavelet_levels=wavelet_cfg.get("levels", 4),
        wavelet_type=wavelet_cfg.get("type", "db4"),
        wavelet_mode=wavelet_cfg.get("mode", "symmetric"),
        mamba_d_state=mamba_cfg.get("d_state", 16),
        mamba_d_conv=mamba_cfg.get("d_conv", 4),
        mamba_expand=mamba_cfg.get("expand", 2),
        num_mamba_blocks=mamba_cfg.get("num_blocks", 2),
        horizons=seq_cfg.get("horizons", [1, 5, 10, 21]),
        dropout=dropout_cfg.get("embedding", 0.1),
        dropout_fusion=dropout_cfg.get("fusion", 0.15),
        use_wgmsp=m.get("use_wgmsp", True),
        use_dare=m.get("use_dare", True),
        use_mamba=m.get("use_mamba", True),
    )

    if device is not None:
        model = model.to(device)

    from loguru import logger
    n_params = model.count_parameters()
    logger.info(f"MS-DGSTMamba-XAI built: {n_params:,} trainable parameters")

    return model
