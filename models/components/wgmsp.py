"""models/components/wgmsp.py — Wavelet-Gated Multi-Scale Pyramid (WGMSP).

First core novelty of MS-DGSTMamba-XAI. A genuine multi-level **Daubechies-4
discrete wavelet transform** is applied along the temporal axis of the embedded
sequence; each scale (one approximation + per-level detail sub-bands) is passed
through an independent **learnable sigmoid gate** so the network can adaptively
suppress noise-dominated scales and amplify informative ones before residual
fusion.

The DWT is implemented with fixed db4 analysis filters as a differentiable,
strided depthwise convolution, so the frequency decomposition is exact and runs
identically on CPU and GPU without any optional dependency. (`pytorch_wavelets`
is intentionally not required — its custom autograd cannot back-prop through
float16 and was the source of mixed-precision failures in the original code.)
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Daubechies-4 (db4) decomposition filters (PyWavelets convention, low-pass).
_DB4_DEC_LO: List[float] = [
    -0.010597401784997278, 0.032883011666982945, 0.030841381835986965,
    -0.18703481171888114, -0.02798376941698385, 0.6308807679295904,
    0.7148465705525415, 0.23037781330885523,
]


def _qmf_hi(dec_lo: List[float]) -> List[float]:
    """High-pass analysis filter from the low-pass via the QMF relation."""
    n = len(dec_lo)
    hi = [((-1) ** k) * dec_lo[n - 1 - k] for k in range(n)]
    return hi


class DWT1D(nn.Module):
    """Multi-level 1-D DWT along the last axis using fixed db4 filters.

    Operates on tensors shaped (M, C, L); each of the C channels is transformed
    independently (depthwise). Returns, for each level s = 1..J, the level-s
    approximation and detail coefficients up-sampled back to length L.
    """

    def __init__(self, levels: int = 3, wavelet: str = "db4") -> None:
        super().__init__()
        self.levels = levels
        lo = _DB4_DEC_LO
        hi = _qmf_hi(lo)
        self.filt_len = len(lo)
        # Register as buffers so they move with the module's device/dtype.
        self.register_buffer("dec_lo", torch.tensor(lo, dtype=torch.float32).flip(0).view(1, 1, -1))
        self.register_buffer("dec_hi", torch.tensor(hi, dtype=torch.float32).flip(0).view(1, 1, -1))

    def _conv_down(self, x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
        """Depthwise stride-2 convolution with reflect padding. x: (M, C, L)."""
        M, C, L = x.shape
        pad = self.filt_len - 1
        xp = F.pad(x, (pad, pad), mode="reflect") if L > pad else F.pad(x, (pad, pad))
        w = filt.to(x.dtype).expand(C, 1, self.filt_len)
        return F.conv1d(xp, w, stride=2, groups=C)

    def forward(self, x: torch.Tensor, target_len: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        approx = x
        for _ in range(self.levels):
            a = self._conv_down(approx, self.dec_lo)
            d = self._conv_down(approx, self.dec_hi)
            a_up = F.interpolate(a, size=target_len, mode="linear", align_corners=False)
            d_up = F.interpolate(d, size=target_len, mode="linear", align_corners=False)
            out.append((a_up, d_up))
            approx = a
        return out


class WaveletGatedMultiScalePyramid(nn.Module):
    """Wavelet-Gated Multi-Scale Pyramid (WGMSP).

    Args:
        hidden_dim: Feature dimensionality H.
        levels: Number of DWT levels J.
        wavelet: Wavelet family (db4 supported natively).
        mode: Kept for API compatibility (reflect padding is used).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        levels: int = 3,
        wavelet: str = "db4",
        mode: str = "symmetric",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.levels = levels

        self.dwt = DWT1D(levels=levels, wavelet=wavelet)

        # Per-scale: fuse [approx | detail] (2H) -> H
        self.scale_projections = nn.ModuleList([
            nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(levels)
        ])
        # Per-scale: pooled feature -> gate scalar
        self.gate_projections = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(levels)
        ])
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, L, H)
        Returns:
            (B, N, L, H)
        """
        # Run in float32 with autocast disabled — the strided conv / interpolate
        # cascade is numerically delicate under fp16. Cast back at the boundary.
        input_dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()
            B, N, L, H = x.shape
            x_flat = x.reshape(B * N, L, H).permute(0, 2, 1)   # (B*N, H, L)

            scales = self.dwt(x_flat, target_len=L)            # J x (approx_up, detail_up)
            fused = torch.zeros_like(x_flat)

            for s_idx in range(self.levels):
                approx_up, detail_up = scales[s_idx]           # (B*N, H, L) each
                scale_feat = torch.cat([approx_up, detail_up], dim=1)  # (B*N, 2H, L)
                scale_feat = scale_feat.permute(0, 2, 1)       # (B*N, L, 2H)
                scale_feat = self.scale_projections[s_idx](scale_feat)  # (B*N, L, H)

                pooled = scale_feat.mean(dim=1)                # (B*N, H)
                gate = torch.sigmoid(self.gate_projections[s_idx](pooled)).unsqueeze(1)  # (B*N,1,1)
                gated = (gate * scale_feat).permute(0, 2, 1)   # (B*N, H, L)
                fused = fused + gated

            output = fused + x_flat                            # residual fusion
            output = output.permute(0, 2, 1)                   # (B*N, L, H)
            output = self.layer_norm(output)
            output = self.dropout(output)
            output = output.reshape(B, N, L, H)

        return output.to(input_dtype)
