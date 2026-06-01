"""explainability/integrated_gradients.py — Integrated Gradients via Captum.

Computes attributions for each input feature using IG with n_steps=50
interpolation steps between a zero baseline and the input.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

try:
    from captum.attr import IntegratedGradients, NoiseTunnel
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    logger.warning("captum not installed. Integrated Gradients will be skipped.")


class IGExplainer:
    """Integrated Gradients explainer for MS-DGSTMamba-XAI.

    Attributes:
        model: Trained model.
        feature_names: 67 feature names.
        device: Computation device.
        n_steps: IG interpolation steps (default 50).
        horizon_idx: Target output index (0-3).
        stock_idx: Which stock to explain (or None for mean).
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        device: torch.device,
        n_steps: int = 50,
        horizon_idx: int = 0,
        stock_idx: Optional[int] = None,
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.device = device
        self.n_steps = n_steps
        self.horizon_idx = horizon_idx
        self.stock_idx = stock_idx

        self.attributions: Optional[np.ndarray] = None   # (n_samples, N, L, F)
        self.mean_abs_ig: Optional[np.ndarray] = None     # (F,)

    # ------------------------------------------------------------------
    # Forward wrapper for captum
    # ------------------------------------------------------------------

    def _forward_fn(self, x: torch.Tensor) -> torch.Tensor:
        """Returns scalar per sample for target horizon."""
        out = self.model(x)  # (B, N, K)
        if self.stock_idx is not None:
            return out[:, self.stock_idx, self.horizon_idx].unsqueeze(1)  # (B, 1)
        return out[:, :, self.horizon_idx].mean(dim=1, keepdim=True)  # (B, 1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        data_loader: torch.utils.data.DataLoader,
        n_samples: int = 200,
        baseline: str = "zero",
    ) -> Dict[str, np.ndarray]:
        """Compute IG attributions.

        Args:
            data_loader: DataLoader supplying (x, y) batches.
            n_samples: Number of samples to explain.
            baseline: 'zero' (zeros) or 'mean' (dataset mean).

        Returns:
            dict with 'attributions' (n, N, L, F), 'mean_abs_ig' (F,),
            'feature_names' (F,), 'delta' (convergence diagnostic).
        """
        if not CAPTUM_AVAILABLE:
            logger.error("captum not available. Returning zeros.")
            F = len(self.feature_names)
            return {
                "attributions": np.zeros((n_samples, 1, 1, F)),
                "mean_abs_ig": np.zeros(F),
                "feature_names": np.array(self.feature_names),
                "delta": np.array([float("nan")]),
            }

        self.model.eval()
        samples, baselines_list = self._collect(data_loader, n_samples, baseline)

        inp = torch.tensor(samples, dtype=torch.float32, device=self.device)
        base = torch.tensor(baselines_list, dtype=torch.float32, device=self.device)

        ig = IntegratedGradients(self._forward_fn)

        logger.info(f"Computing Integrated Gradients (n_steps={self.n_steps}) on {n_samples} samples...")
        try:
            # Process in mini-batches to avoid OOM
            batch_size = 32
            all_attrs = []
            all_deltas = []
            for i in range(0, n_samples, batch_size):
                inp_b = inp[i : i + batch_size]
                base_b = base[i : i + batch_size]
                attr, delta = ig.attribute(
                    inp_b,
                    baselines=base_b,
                    n_steps=self.n_steps,
                    return_convergence_delta=True,
                )
                all_attrs.append(attr.detach().cpu().numpy())
                all_deltas.append(delta.detach().cpu().numpy())

            self.attributions = np.concatenate(all_attrs, axis=0)   # (n, N, L, F)
            delta_arr = np.concatenate(all_deltas, axis=0)
            self.mean_abs_ig = np.abs(self.attributions).mean(axis=(0, 1, 2))  # (F,)

            logger.info(
                f"IG complete. Mean |delta| = {np.abs(delta_arr).mean():.6f}"
            )

        except Exception as e:
            logger.error(f"IG computation failed: {e}")
            F = len(self.feature_names)
            self.attributions = np.zeros((n_samples, 1, 1, F))
            self.mean_abs_ig = np.zeros(F)
            delta_arr = np.array([float("nan")])

        return {
            "attributions": self.attributions,
            "mean_abs_ig": self.mean_abs_ig,
            "feature_names": np.array(self.feature_names),
            "delta": delta_arr,
        }

    def top_features(self, k: int = 20) -> List[Tuple[str, float]]:
        """Return top-k features by mean |IG attribution|."""
        if self.mean_abs_ig is None:
            raise RuntimeError("Call compute() first.")
        idx = np.argsort(self.mean_abs_ig)[::-1][:k]
        return [(self.feature_names[i], float(self.mean_abs_ig[i])) for i in idx]

    def save(self, output_dir: str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "ig_attributions.npy", self.attributions)
        np.save(out / "ig_mean_abs.npy", self.mean_abs_ig)
        np.save(out / "ig_feature_names.npy", np.array(self.feature_names))
        logger.info(f"IG attributions saved to {out}")

    @classmethod
    def load(cls, output_dir: str) -> Dict[str, np.ndarray]:
        out = Path(output_dir)
        return {
            "attributions": np.load(out / "ig_attributions.npy"),
            "mean_abs_ig": np.load(out / "ig_mean_abs.npy"),
            "feature_names": np.load(out / "ig_feature_names.npy", allow_pickle=True),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _collect(
        self,
        loader: torch.utils.data.DataLoader,
        n: int,
        baseline_mode: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Collect samples and construct baseline tensor."""
        samples = []
        for batch in loader:
            samples.append(batch[0].numpy())  # batch is (x, y, dates) tuple
            if sum(s.shape[0] for s in samples) >= n:
                break
        if not samples:
            raise ValueError("DataLoader is empty; cannot collect IG samples.")
        arr = np.concatenate(samples, axis=0)[:n]

        if baseline_mode == "zero":
            base = np.zeros_like(arr)
        elif baseline_mode == "mean":
            base = np.tile(arr.mean(axis=0, keepdims=True), (n, 1, 1, 1))
        else:
            base = np.zeros_like(arr)

        return arr, base
