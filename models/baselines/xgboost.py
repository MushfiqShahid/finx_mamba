"""models/baselines/xgboost.py — XGBoost baseline (one regressor per horizon)."""
from __future__ import annotations

import pickle
from typing import Dict, Optional

import numpy as np
from loguru import logger

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logger.warning("xgboost not available.")


class XGBoostBaseline:
    """XGBoost multi-horizon regressor (one model per horizon, stocks pooled).

    Accepts X: (n_samples, F) and y: (n_samples, K).
    """

    def __init__(
        self,
        max_depth: int = 8,
        learning_rate: float = 0.05,
        n_estimators: int = 500,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        self.params = {
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "n_jobs": -1,
            "verbosity": 0,
        }
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        self.models: Dict[int, object] = {}

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        if not XGB_AVAILABLE:
            logger.error("XGBoost not available.")
            return
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32)
        K = y_train.shape[-1]
        self.num_horizons = K
        for k in range(K):
            y_k = y_train[:, k]
            mask = ~np.isnan(y_k)
            if mask.sum() < 50:
                continue
            model = xgb.XGBRegressor(**self.params)
            model.fit(X_train[mask], y_k[mask])
            self.models[k] = model
        logger.info(f"XGBoost: fitted {len(self.models)} horizon models.")

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        preds = np.zeros((n, self.num_horizons), dtype=np.float32)
        for k in range(self.num_horizons):
            if k in self.models:
                preds[:, k] = self.models[k].predict(X)
        return preds

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "XGBoostBaseline":
        with open(path, "rb") as f:
            return pickle.load(f)
