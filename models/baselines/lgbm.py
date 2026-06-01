"""models/baselines/lgbm.py — LightGBM baseline (one regressor per horizon)."""
from __future__ import annotations

import pickle
from typing import Dict, Optional

import numpy as np
from loguru import logger

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    logger.warning("lightgbm not available.")


class LGBMBaseline:
    """LightGBM multi-horizon regressor.

    Trains one gradient-boosted model per forecast horizon on the flattened
    last-timestep feature vector (all stocks pooled). Accepts
    X: (n_samples, F) and y: (n_samples, K).
    """

    def __init__(
        self,
        num_leaves: int = 63,
        learning_rate: float = 0.05,
        n_estimators: int = 500,
        early_stopping_rounds: int = 50,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        self.params = {
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "verbose": -1,
            "n_jobs": -1,
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.num_stocks = num_stocks
        self.num_horizons = num_horizons
        self.models: Dict[int, object] = {}  # horizon_idx -> model

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        if not LGBM_AVAILABLE:
            logger.error("LightGBM not available. Cannot fit.")
            return
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        K = y_train.shape[-1]
        self.num_horizons = K
        for k in range(K):
            y_k = y_train[:, k]
            mask = ~np.isnan(y_k)
            if mask.sum() < 50:
                logger.warning(f"LGBM: insufficient data for horizon {k}")
                continue
            model = lgb.LGBMRegressor(**self.params)
            if X_val is not None and y_val is not None:
                yv = np.asarray(y_val)[:, k]
                vmask = ~np.isnan(yv)
                model.fit(
                    X_train[mask], y_k[mask],
                    eval_set=[(np.asarray(X_val)[vmask], yv[vmask])],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
            else:
                model.fit(X_train[mask], y_k[mask])
            self.models[k] = model
        logger.info(f"LGBM: fitted {len(self.models)} horizon models.")

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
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
    def load(path: str) -> "LGBMBaseline":
        with open(path, "rb") as f:
            return pickle.load(f)
