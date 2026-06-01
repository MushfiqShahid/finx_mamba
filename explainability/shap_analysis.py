"""explainability/shap_analysis.py — SHAP-based feature attribution.

Uses shap.GradientExplainer with 100 background samples and 200 test samples
to compute per-feature importance for each stock × horizon.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("shap not installed. SHAP explanations will be skipped.")


class SHAPExplainer:
    """SHAP GradientExplainer wrapper for MS-DGSTMamba-XAI.

    Computes mean |SHAP| values aggregated over stocks and time.

    Args:
        model: The trained MSDGSTMambaXAI model.
        feature_names: List of 67 feature column names.
        device: torch device.
        n_background: Number of background samples for GradientExplainer.
        n_test: Number of test samples to explain.
        horizon_idx: Which horizon to explain (0-3 for [1,5,10,21]).
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        device: torch.device,
        n_background: int = 100,
        n_test: int = 200,
        horizon_idx: int = 0,
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.device = device
        self.n_background = n_background
        self.n_test = n_test
        self.horizon_idx = horizon_idx
        self.shap_values: Optional[np.ndarray] = None  # (n_test, N, L, F)
        self.mean_abs_shap: Optional[np.ndarray] = None  # (F,)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        background_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
    ) -> Dict[str, np.ndarray]:
        """Compute SHAP values.

        Returns:
            dict with keys: 'shap_values' (n_test, N, L, F),
                            'mean_abs_shap' (F,),
                            'feature_names' (F,)
        """
        if not SHAP_AVAILABLE:
            logger.error("shap not available. Returning zeros.")
            F = len(self.feature_names)
            return {
                "shap_values": np.zeros((self.n_test, 1, 1, F)),
                "mean_abs_shap": np.zeros(F),
                "feature_names": np.array(self.feature_names),
            }

        self.model.eval()
        background = self._collect_samples(background_loader, self.n_background)
        test_data = self._collect_samples(test_loader, self.n_test)

        background_t = torch.tensor(background, dtype=torch.float32, device=self.device)
        test_t = torch.tensor(test_data, dtype=torch.float32, device=self.device)

        # Wrapper: model forward for a specific horizon & averaged over stocks
        def model_fn(x: torch.Tensor) -> torch.Tensor:
            """x: (B, N, L, F) → scalar per sample (mean over N stocks)."""
            with torch.no_grad():
                out = self.model(x)  # (B, N, K)
            return out[:, :, self.horizon_idx].mean(dim=1, keepdim=True)  # (B, 1)

        logger.info(
            f"Computing SHAP with {self.n_background} background / {self.n_test} test samples..."
        )
        try:
            explainer = shap.GradientExplainer(model_fn, background_t)
            raw_shap = explainer.shap_values(test_t)  # list or array

            if isinstance(raw_shap, list):
                shap_arr = raw_shap[0]  # (n_test, N, L, F)
            else:
                shap_arr = raw_shap

            self.shap_values = shap_arr
            self.mean_abs_shap = np.abs(shap_arr).mean(axis=(0, 1, 2))  # → (F,)

            logger.info("SHAP computation complete.")
        except Exception as e:
            logger.error(f"SHAP computation failed: {e}")
            F = len(self.feature_names)
            self.shap_values = np.zeros((self.n_test, 1, 1, F))
            self.mean_abs_shap = np.zeros(F)

        return {
            "shap_values": self.shap_values,
            "mean_abs_shap": self.mean_abs_shap,
            "feature_names": np.array(self.feature_names),
        }

    def top_features(self, k: int = 20) -> List[Tuple[str, float]]:
        """Return top-k features by mean |SHAP|.

        Returns:
            List of (feature_name, mean_abs_shap) sorted descending.
        """
        if self.mean_abs_shap is None:
            raise RuntimeError("Call compute() first.")
        idx = np.argsort(self.mean_abs_shap)[::-1][:k]
        return [(self.feature_names[i], float(self.mean_abs_shap[i])) for i in idx]

    def save(self, output_dir: str) -> None:
        """Save SHAP arrays to numpy files."""
        if self.shap_values is None:
            logger.warning("No SHAP values to save.")
            return
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "shap_values.npy", self.shap_values)
        np.save(out / "mean_abs_shap.npy", self.mean_abs_shap)
        np.save(out / "feature_names.npy", np.array(self.feature_names))
        logger.info(f"SHAP values saved to {out}")

    @classmethod
    def load(cls, output_dir: str) -> Dict[str, np.ndarray]:
        """Load previously saved SHAP results."""
        out = Path(output_dir)
        return {
            "shap_values": np.load(out / "shap_values.npy"),
            "mean_abs_shap": np.load(out / "mean_abs_shap.npy"),
            "feature_names": np.load(out / "feature_names.npy", allow_pickle=True),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _collect_samples(
        self, loader: torch.utils.data.DataLoader, n: int
    ) -> np.ndarray:
        """Collect n samples from dataloader as numpy array."""
        samples = []
        for batch in loader:
            x = batch[0].numpy()  # (B, N, L, F) — batch is (x, y, dates) tuple
            samples.append(x)
            if sum(s.shape[0] for s in samples) >= n:
                break
        if not samples:
            raise ValueError("DataLoader is empty; cannot collect SHAP samples.")
        arr = np.concatenate(samples, axis=0)[:n]
        return arr
