"""models/baselines/arima.py — ARIMA baseline (statsmodels, per stock).

Fits one ARIMA model per stock on the **training** log-returns (order selected
by AIC over a small grid) and forecasts multi-horizon cumulative log-returns.
Uses statsmodels (pmdarima is avoided as it fails to build on recent NumPy).
"""
from __future__ import annotations

import pickle
import warnings
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.arima.model import ARIMA as _SMARIMA
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logger.warning("statsmodels not available. ARIMA baseline will return zeros.")


class ARIMABaseline:
    """Per-stock ARIMA baseline on log-returns."""

    def __init__(
        self,
        max_p: int = 3,
        max_q: int = 3,
        max_d: int = 1,
        num_stocks: int = 10,
        num_horizons: int = 4,
        horizons: Optional[List[int]] = None,
    ) -> None:
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        self.horizons = horizons or [1, 5, 10, 21]
        self.orders: Dict[int, tuple] = {}
        self.train_returns: Dict[int, np.ndarray] = {}

    def _select_order(self, y: np.ndarray) -> tuple:
        best_aic, best_order = np.inf, (1, 0, 0)
        for p in range(self.max_p + 1):
            for d in range(self.max_d + 1):
                for q in range(self.max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = _SMARIMA(y, order=(p, d, q)).fit()
                        if res.aic < best_aic:
                            best_aic, best_order = res.aic, (p, d, q)
                    except Exception:
                        continue
        return best_order

    def fit(self, close_prices: np.ndarray) -> None:
        """Fit per-stock ARIMA on training log-returns. close_prices: (T, N)."""
        if not STATSMODELS_AVAILABLE:
            logger.warning("ARIMA fitting skipped (statsmodels not available).")
            return
        T, N = close_prices.shape
        for n in range(N):
            r = np.log(close_prices[1:, n] / (close_prices[:-1, n] + 1e-12))
            r = r[np.isfinite(r)]
            if len(r) < 60:
                continue
            self.train_returns[n] = r
            self.orders[n] = self._select_order(r)
        logger.info(f"ARIMA: fitted {len(self.orders)} per-stock models.")

    def predict(self, close_prices: np.ndarray) -> np.ndarray:
        """Multi-horizon forecast for each test anchor. close_prices: (T, N) test prices.

        Returns predictions (T, N, K) of cumulative log-returns over each horizon.
        A light rolling scheme is used: at each test step the model is re-fit on
        the expanding return history (capped for speed) and forecasts max(h) ahead.
        """
        T, N = close_prices.shape
        K = self.num_horizons
        preds = np.zeros((T, N, K), dtype=np.float32)
        if not STATSMODELS_AVAILABLE or not self.orders:
            return preds

        max_h = max(self.horizons)
        for n in range(N):
            if n not in self.orders:
                continue
            order = self.orders[n]
            hist = list(self.train_returns.get(n, []))
            test_r = np.log(close_prices[1:, n] / (close_prices[:-1, n] + 1e-12))
            test_r = np.nan_to_num(test_r)
            for t in range(T):
                try:
                    series = np.asarray(hist[-750:])  # cap history for speed
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = _SMARIMA(series, order=order).fit()
                    fc = np.asarray(res.forecast(steps=max_h))
                    for k_idx, h in enumerate(self.horizons):
                        preds[t, n, k_idx] = float(np.sum(fc[:h]))
                except Exception:
                    pass
                if t < len(test_r):
                    hist.append(test_r[t])
        return preds

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "ARIMABaseline":
        with open(path, "rb") as f:
            return pickle.load(f)
