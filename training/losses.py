"""training/losses.py — Compound loss function for MS-DGSTMamba-XAI."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchsort
    TORCHSORT_AVAILABLE = True
except ImportError:
    TORCHSORT_AVAILABLE = False


class HuberLossComponent(nn.Module):
    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        self.delta = delta
        self.huber = nn.HuberLoss(delta=delta, reduction="mean")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.huber(pred, target)


class DirectionalLossComponent(nn.Module):
    def __init__(self, alpha: float = 5.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(1 - torch.tanh(self.alpha * pred * target))


class RankCorrelationLossComponent(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def _soft_spearman(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not TORCHSORT_AVAILABLE:
            return 1.0 - F.mse_loss(pred, target)  # FIX: was returning MSE not correlation proxy

        if pred.dim() == 1:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)

        pred_ranks = torchsort.soft_rank(pred, regularization_strength=1.0)
        target_ranks = torchsort.soft_rank(target, regularization_strength=1.0)

        pred_r = pred_ranks - pred_ranks.mean(dim=-1, keepdim=True)
        target_r = target_ranks - target_ranks.mean(dim=-1, keepdim=True)

        cov = (pred_r * target_r).sum(dim=-1)
        norm = pred_r.norm(dim=-1) * target_r.norm(dim=-1) + 1e-8
        corr = cov / norm
        return corr.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        K = pred.shape[-1]
        total_corr = torch.zeros(1, device=pred.device)
        for k in range(K):
            p_k = pred[:, :, k]
            t_k = target[:, :, k]
            total_corr = total_corr + self._soft_spearman(p_k, t_k)
        return 1 - total_corr / K


class SharpeRegularizationComponent(nn.Module):
    def __init__(self, clamp: float = 2.0) -> None:
        super().__init__()
        self.clamp = clamp

    def forward(self, pred: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.reshape(-1)
        sharpe = pred_flat.mean() / (pred_flat.std() + 1e-6)
        return torch.clamp(-sharpe, -self.clamp, self.clamp)


class CompoundLoss(nn.Module):
    """Compound loss: L_total = λ1*L_huber + λ2*L_dir + λ3*L_rank + λ4*L_sharpe"""

    def __init__(
        self,
        lambda_huber: float = 1.0,
        lambda_dir: float = 0.3,
        lambda_rank: float = 0.2,
        lambda_sharpe: float = 0.1,
        huber_delta: float = 1.0,
        directional_alpha: float = 5.0,
        sharpe_clamp: float = 2.0,
        active_horizons: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.lambda_huber = lambda_huber
        self.lambda_dir = lambda_dir
        self.lambda_rank = lambda_rank
        self.lambda_sharpe = lambda_sharpe
        self.active_horizons = active_horizons

        self.huber = HuberLossComponent(delta=huber_delta)
        self.directional = DirectionalLossComponent(alpha=directional_alpha)
        self.rank = RankCorrelationLossComponent()
        self.sharpe_reg = SharpeRegularizationComponent(clamp=sharpe_clamp)

        # Store default horizons for curriculum index lookup
        self._all_horizons: List[int] = [1, 5, 10, 21]

    def set_active_horizons(self, horizons: List[int]) -> None:
        """Set active horizons for curriculum learning (list of horizon VALUES, e.g. [1, 5])."""
        self.active_horizons = horizons

    def _horizon_values_to_indices(
        self,
        horizon_values: List[int],
        all_horizons: List[int] = [1, 5, 10, 21],
    ) -> List[int]:
        return [all_horizons.index(h) for h in horizon_values if h in all_horizons]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        # FIX: curriculum masking used horizon VALUES not indices;
        # converted properly via _horizon_values_to_indices
        if self.active_horizons is not None:
            K = pred.shape[-1]
            all_h = self._all_horizons[:K]
            horizon_indices = self._horizon_values_to_indices(self.active_horizons, all_h)
            if horizon_indices:
                pred = pred[:, :, horizon_indices]
                target = target[:, :, horizon_indices]

        l_huber = self.huber(pred, target)
        l_dir = self.directional(pred, target)
        l_rank = self.rank(pred, target)
        l_sharpe = self.sharpe_reg(pred)

        total = (
            self.lambda_huber * l_huber
            + self.lambda_dir * l_dir
            + self.lambda_rank * l_rank
            + self.lambda_sharpe * l_sharpe
        )

        return {
            "total": total,
            "huber": l_huber.detach(),
            "directional": l_dir.detach(),
            "rank": l_rank.detach(),
            "sharpe_reg": l_sharpe.detach(),
        }


def build_criterion(config: dict) -> CompoundLoss:
    """Build CompoundLoss from config."""
    loss_cfg = config.get("training", {}).get("loss", {})
    sharpe_clamp_raw = loss_cfg.get("sharpe_clamp", [-2.0, 2.0])
    sharpe_clamp = max(abs(c) for c in sharpe_clamp_raw)
    return CompoundLoss(
        lambda_huber=loss_cfg.get("lambda_huber", 1.0),
        lambda_dir=loss_cfg.get("lambda_directional", 0.3),
        lambda_rank=loss_cfg.get("lambda_rank", 0.2),
        lambda_sharpe=loss_cfg.get("lambda_sharpe", 0.1),
        huber_delta=loss_cfg.get("huber_delta", 1.0),
        directional_alpha=loss_cfg.get("directional_alpha", 5.0),
        sharpe_clamp=sharpe_clamp,
    )
