"""utils/data_loader.py — PyTorch Dataset and DataLoader for multi-stock sequences."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Feature group -> scaler type
# ---------------------------------------------------------------------------

PRICE_COLS = [
    "open", "high", "low", "close",
    "sma_5", "sma_10", "sma_20", "sma_50", "sma_200",
    "ema_12", "ema_26", "dema_20", "tema_20", "wma_20",
    "bb_upper", "bb_middle", "bb_lower",
    "kc_upper", "kc_lower",
    "donchian_upper_20", "donchian_lower_20",
    "parabolic_sar",
    "ichimoku_tenkan_9", "ichimoku_kijun_26",
    "vwap_20",
]
VOLUME_COLS = ["volume", "obv", "adl", "force_index_13"]
BOUNDED_COLS = ["rsi_14", "stochastic_k", "stochastic_d", "williams_r", "mfi_14", "cmf_20"]
UNBOUNDED_COLS = ["macd_line", "macd_signal", "macd_histogram", "roc_12", "cci_20"]
CROSS_COLS = [
    "rolling_corr_index_30", "relative_strength_30", "beta_60",
    "lead_lag_corr_1", "lead_lag_corr_5",
    "sector_relative_perf", "dispersion_20",
    "return_1d", "return_5d", "return_10d", "log_return_1d",
    "bb_width", "atr_14", "hv_30",
    "high_low_ratio", "close_open_ratio", "volume_sma_ratio",
    "price_position_in_range", "gap_open", "intraday_volatility",
]
NO_SCALE_COLS = [
    "market_regime_indicator",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "quarter_indicator",
    "hmm_regime_prob",
]

COLUMN_GROUPS: Dict[str, str] = {}
for c in PRICE_COLS:    COLUMN_GROUPS[c] = "price"
for c in VOLUME_COLS:   COLUMN_GROUPS[c] = "volume"
for c in BOUNDED_COLS:  COLUMN_GROUPS[c] = "bounded"
for c in UNBOUNDED_COLS: COLUMN_GROUPS[c] = "unbounded"
for c in CROSS_COLS:    COLUMN_GROUPS[c] = "cross"
for c in NO_SCALE_COLS: COLUMN_GROUPS[c] = "none"


class MultiStockScaler:
    def __init__(self) -> None:
        self.scalers: Dict[str, object] = {}
        self.feature_columns: List[str] = []
        self._fitted = False

    def fit(self, X: np.ndarray, feature_columns: List[str]) -> "MultiStockScaler":
        self.feature_columns = feature_columns
        T, N, F = X.shape
        X_flat = X.reshape(-1, F)

        for col_idx, col_name in enumerate(feature_columns):
            group = COLUMN_GROUPS.get(col_name, "cross")
            col_data = X_flat[:, col_idx].reshape(-1, 1)

            if group == "none":
                continue

            if group == "price":
                col_data = np.log1p(np.abs(col_data)) * np.sign(col_data)
                scaler = RobustScaler()
                valid = col_data[~np.isnan(col_data).flatten()].reshape(-1, 1)
                if len(valid) > 0:
                    scaler.fit(valid)
                    self.scalers[col_name] = ("price", scaler)

            elif group == "volume":
                col_data_safe = np.log1p(np.abs(col_data))
                scaler = RobustScaler()
                valid = col_data_safe[~np.isnan(col_data_safe).flatten()].reshape(-1, 1)
                if len(valid) > 0:
                    scaler.fit(valid)
                    self.scalers[col_name] = ("volume", scaler)

            elif group == "bounded":
                scaler = MinMaxScaler(feature_range=(-1, 1))
                valid = col_data[~np.isnan(col_data).flatten()].reshape(-1, 1)
                if len(valid) > 0:
                    scaler.fit(valid)
                    self.scalers[col_name] = ("bounded", scaler)

            elif group in ("unbounded", "cross"):
                scaler = StandardScaler()
                valid = col_data[~np.isnan(col_data).flatten()].reshape(-1, 1)
                if len(valid) > 0:
                    scaler.fit(valid)
                    self.scalers[col_name] = ("std", scaler)

        self._fitted = True
        logger.info(f"MultiStockScaler fitted on {T}×{N}×{F} data with {len(self.scalers)} scalers.")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted yet.")
        T, N, F = X.shape
        X_out = X.copy().astype(np.float32)
        X_flat = X_out.reshape(-1, F)

        for col_idx, col_name in enumerate(self.feature_columns):
            if col_name not in self.scalers:
                continue
            stype, scaler = self.scalers[col_name]
            col = X_flat[:, col_idx].copy()
            nan_mask = np.isnan(col)
            col_valid = col[~nan_mask].reshape(-1, 1)

            if len(col_valid) == 0:
                continue

            if stype == "price":
                col_valid = np.log1p(np.abs(col_valid)) * np.sign(col_valid)
            elif stype == "volume":
                col_valid = np.log1p(np.abs(col_valid))

            col_valid = scaler.transform(col_valid).flatten()
            col[~nan_mask] = col_valid
            X_flat[:, col_idx] = col

        return X_flat.reshape(T, N, F)

    def fit_transform(self, X: np.ndarray, feature_columns: List[str]) -> np.ndarray:
        self.fit(X, feature_columns)
        return self.transform(X)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Scaler saved to {path}")

    @staticmethod
    def load(path: str) -> "MultiStockScaler":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Target computation
# ---------------------------------------------------------------------------

def compute_targets(
    price_data: np.ndarray,
    close_col_idx: int = 3,
    horizons: List[int] = [1, 5, 10, 21],
) -> np.ndarray:
    T, N, F = price_data.shape
    K = len(horizons)
    close = price_data[:, :, close_col_idx]
    targets = np.full((T, N, K), np.nan, dtype=np.float32)

    for k_idx, h in enumerate(horizons):
        future_close = np.full_like(close, np.nan)
        future_close[:T - h] = close[h:]
        with np.errstate(divide="ignore", invalid="ignore"):
            targets[:, :, k_idx] = np.log(future_close / (close + 1e-12))

    return targets


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MultiStockDataset(Dataset):
    """Sliding-window dataset over a single contiguous (train/val/test) split.

    The window x = features[idx : idx+L] (scaled), the target y is the
    multi-horizon log-return anchored at the *last* timestep of the window
    (t = idx + L - 1), and ``anchor_close`` is the **raw** (un-scaled) close
    price at t — required to map log-return predictions back into price space
    for the per-company price figures.
    """

    def __init__(
        self,
        data_array: np.ndarray,
        targets: np.ndarray,
        dates: np.ndarray,
        lookback: int = 60,
        horizons: Optional[List[int]] = None,
        close_raw: Optional[np.ndarray] = None,
    ) -> None:
        self.X = data_array
        self.y = targets
        self.dates = dates
        self.L = lookback
        self.horizons = horizons if horizons is not None else [1, 5, 10, 21]
        self.max_horizon = max(self.horizons)
        # Raw (un-scaled) close prices for this split, shape (T_split, N).
        self.close_raw = close_raw

    def __len__(self) -> int:
        return max(0, len(self.X) - self.L - self.max_horizon + 1)

    @property
    def anchor_close(self) -> Optional[np.ndarray]:
        """Ordered raw close price at each sample's prediction anchor, (len, N)."""
        if self.close_raw is None:
            return None
        n = len(self)
        if n == 0:
            return np.zeros((0, self.close_raw.shape[1]), dtype=np.float32)
        idxs = np.arange(n) + self.L - 1
        return self.close_raw[idxs].astype(np.float32)

    @property
    def anchor_dates(self) -> np.ndarray:
        """Ordered prediction-anchor date for each sample, (len,)."""
        n = len(self)
        if n == 0:
            return np.array([])
        idxs = np.arange(n) + self.L - 1
        return np.asarray(self.dates)[idxs]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, pd.Timestamp]:
        x = self.X[idx: idx + self.L]          # (L, N, F)
        x = np.transpose(x, (1, 0, 2))         # (N, L, F)
        y = self.y[idx + self.L - 1]           # (N, K)
        d = self.dates[idx + self.L - 1]

        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.from_numpy(y.astype(np.float32)),
            d,
        )


def custom_collate(batch):
    xs, ys, dates = zip(*batch)
    return torch.stack(xs), torch.stack(ys), list(dates)


# FIX: build_dataloaders signature was inconsistent between definition and callers.
# train.py / main.py called it with (aligned_list, scaler=scaler, lookback=..., horizons=...,
# train_ratio=..., val_ratio=..., batch_size=...) but the function expected
# (data_array, targets, dates, train_idx, val_idx, test_idx, ...).
# Rewritten to accept BOTH calling conventions:
#   (a) raw aligned list of DataFrames + scaler (old callers)
#   (b) pre-split arrays (new direct callers)
def build_dataloaders(
    data,
    targets: Optional[np.ndarray] = None,
    dates: Optional[np.ndarray] = None,
    train_idx: Optional[np.ndarray] = None,
    val_idx: Optional[np.ndarray] = None,
    test_idx: Optional[np.ndarray] = None,
    scaler: Optional[MultiStockScaler] = None,
    lookback: int = 60,
    horizons: Optional[List[int]] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val, test DataLoaders.

    Accepts either:
      - data as List[pd.DataFrame] (aligned stocks) + scaler, train_ratio, val_ratio
      - data as np.ndarray (T, N, F) + targets + dates + train_idx/val_idx/test_idx
    """
    from utils.feature_engineering import FEATURE_COLUMNS

    if horizons is None:
        horizons = [1, 5, 10, 21]

    # --- Convention (a): raw list of aligned DataFrames ---
    if isinstance(data, list):
        aligned_list = data
        # Stack into (T, N, F)
        arrays = []
        date_index = None
        for df in aligned_list:
            arr = df[FEATURE_COLUMNS].values.astype(np.float32)
            arrays.append(arr)
            if date_index is None:
                date_index = df.index.values

        raw_array = np.stack(arrays, axis=1)  # (T, N, F) — RAW, un-scaled
        T, N, F = raw_array.shape

        # Compute split indices (time-ordered, no shuffling across boundaries)
        n_train = int(T * train_ratio)
        n_val = int(T * val_ratio)
        train_idx = np.arange(0, n_train)
        val_idx = np.arange(n_train, n_train + n_val)
        test_idx = np.arange(n_train + n_val, T)

        # ------------------------------------------------------------------
        # CRITICAL FIX (data integrity): targets are log-returns of the RAW
        # close price and MUST be computed BEFORE any feature scaling.
        # The previous implementation computed them from the *scaled* close
        # column (log1p + RobustScaler), so the model was regressing on a
        # meaningless transformed quantity rather than true log-returns.
        # ------------------------------------------------------------------
        close_col_idx = FEATURE_COLUMNS.index("close")
        raw_close = raw_array[:, :, close_col_idx].copy()  # (T, N) raw prices
        targets = compute_targets(raw_array, close_col_idx=close_col_idx, horizons=horizons)

        # Fit scaler on the TRAIN split only, then transform features.
        data_array = raw_array
        if scaler is not None:
            scaler.fit(raw_array[train_idx], FEATURE_COLUMNS)
            data_array = scaler.transform(raw_array)

        dates = date_index if date_index is not None else np.arange(T)

    else:
        # Convention (b): pre-built arrays (data_array assumed RAW or pre-scaled
        # consistently with the supplied targets).
        data_array = data
        T, N, F = data_array.shape
        if train_idx is None:
            n_train = int(T * train_ratio)
            n_val = int(T * val_ratio)
            train_idx = np.arange(0, n_train)
            val_idx = np.arange(n_train, n_train + n_val)
            test_idx = np.arange(n_train + n_val, T)
        close_col_idx = FEATURE_COLUMNS.index("close")
        raw_close = data_array[:, :, close_col_idx].copy()
        if targets is None:
            targets = compute_targets(data_array, close_col_idx=close_col_idx, horizons=horizons)
        if dates is None:
            dates = np.arange(T)

    def make_dataset(idx):
        return MultiStockDataset(
            data_array[idx],
            targets[idx],
            dates[idx],
            lookback=lookback,
            horizons=horizons,
            close_raw=raw_close[idx],
        )

    train_ds = make_dataset(train_idx)
    val_ds = make_dataset(val_idx)
    test_ds = make_dataset(test_idx)

    logger.info(f"Dataset sizes — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    # FIX: num_workers > 0 on Windows can deadlock with complex objects; default to 0 if no CUDA workers
    safe_workers = min(num_workers, 2)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=safe_workers, pin_memory=pin_memory,
        collate_fn=custom_collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=safe_workers, pin_memory=pin_memory,
        collate_fn=custom_collate,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=safe_workers, pin_memory=pin_memory,
        collate_fn=custom_collate,
    )

    return train_loader, val_loader, test_loader
