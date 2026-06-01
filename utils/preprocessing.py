"""utils/preprocessing.py — CSV parsing, alignment, outlier handling, imputation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import zscore


# ---------------------------------------------------------------------------
# CSV Parsing
# ---------------------------------------------------------------------------

def parse_nasdaq_csv(path: str) -> pd.DataFrame:
    """Parse a NASDAQ historical CSV with dollar-prefixed prices."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    rename_map = {
        "Close/Last": "close",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Volume": "volume",
        "Date": "date",
    }
    df.rename(columns=rename_map, inplace=True)

    for col in ["close", "open", "high", "low"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("$", "", regex=False)
                .str.strip()
                .replace("", np.nan)
                .astype(float)
            )

    if "volume" in df.columns:
        df["volume"] = (
            df["volume"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
            .replace("", np.nan)
            .astype(float)
        )

    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df = df.sort_values("date").reset_index(drop=True)

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after parsing: {missing}. Available: {list(df.columns)}")

    logger.debug(f"Parsed {path}: {len(df)} rows, date range {df['date'].min()} – {df['date'].max()}")
    return df[required]


# ---------------------------------------------------------------------------
# Multi-Stock Alignment
# ---------------------------------------------------------------------------

# FIX: align_stocks originally took Dict but callers (main.py, train.py) pass a List.
# Added overloaded handling: accepts either List[DataFrame] or Dict[str, DataFrame].
def align_stocks(
    stock_dfs,
    stock_names: List[str] | None = None,
    min_coverage: float = 0.5,
):
    """Align multiple stock DataFrames to a common date index.

    Accepts either:
      - a List[pd.DataFrame] (with optional stock_names list), or
      - a Dict[str, pd.DataFrame]

    Returns the same type as input:
      - List[pd.DataFrame] if input was a list
      - Dict[str, pd.DataFrame] if input was a dict
    """
    return_list = isinstance(stock_dfs, list)

    if isinstance(stock_dfs, list):
        if stock_names is None:
            stock_names = [f"stock_{i}" for i in range(len(stock_dfs))]
        stock_dict = dict(zip(stock_names, stock_dfs))
    else:
        stock_dict = stock_dfs
        stock_names = list(stock_dict.keys())

    # Build union of all dates
    all_dates = pd.DatetimeIndex([])
    for df in stock_dict.values():
        date_col = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(df["date"])
        all_dates = all_dates.union(date_col)
    all_dates = all_dates.sort_values()
    logger.info(f"Union date range: {all_dates[0]} – {all_dates[-1]}, {len(all_dates)} days")

    # Reindex each stock
    indexed: Dict[str, pd.DataFrame] = {}
    for ticker, df in stock_dict.items():
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index("date")
        df = df.reindex(all_dates)
        original_mask = ~df["close"].isna()

        df.loc[~original_mask, "volume"] = 0.0

        ohlc_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
        df[ohlc_cols] = df[ohlc_cols].ffill()
        df[ohlc_cols] = df[ohlc_cols].bfill()

        indexed[ticker] = df

    # Drop dates with insufficient coverage
    coverage = pd.DataFrame({
        ticker: (~df["close"].isna()).astype(int)
        for ticker, df in indexed.items()
    }, index=all_dates)
    coverage_rate = coverage.mean(axis=1)
    valid_dates = coverage_rate[coverage_rate >= min_coverage].index
    n_dropped = len(all_dates) - len(valid_dates)
    if n_dropped > 0:
        logger.warning(f"Dropped {n_dropped} dates with <{min_coverage*100:.0f}% stock coverage")

    aligned_dict = {ticker: df.loc[valid_dates] for ticker, df in indexed.items()}
    logger.info(f"Aligned to {len(valid_dates)} common trading days")

    if return_list:
        return [aligned_dict[n] for n in stock_names], stock_names
    return aligned_dict


# ---------------------------------------------------------------------------
# Outlier Detection & Winsorization
# ---------------------------------------------------------------------------

def detect_and_log_outliers(
    df: pd.DataFrame,
    iqr_multiplier: float = 3.0,
    zscore_threshold: float = 4.0,
    rolling_window: int = 60,
    ticker: str = "UNKNOWN",
) -> pd.DataFrame:
    df = df.copy()
    for col in ["close", "volume"]:
        if col not in df.columns:
            continue
        # FIX: fillna(method=...) is deprecated in newer pandas; use ffill() directly
        series = df[col].ffill()

        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower_fence = q1 - iqr_multiplier * iqr
        upper_fence = q3 + iqr_multiplier * iqr
        iqr_flag = (series < lower_fence) | (series > upper_fence)

        roll_mean = series.rolling(rolling_window, min_periods=1).mean()
        roll_std = series.rolling(rolling_window, min_periods=1).std().replace(0, np.nan)
        roll_z = ((series - roll_mean) / roll_std).abs()
        z_flag = roll_z > zscore_threshold

        combined = iqr_flag & z_flag
        df[f"outlier_{col}"] = combined

        n_out = combined.sum()
        if n_out > 0:
            logger.warning(f"{ticker}/{col}: {n_out} outliers detected (IQR+Z-score)")

    return df


def winsorize_train(
    df: pd.DataFrame,
    lower_pct: float = 0.005,
    upper_pct: float = 0.995,
    cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    if cols is None:
        cols = ["close", "volume"]
    df = df.copy()
    bounds: Dict[str, Tuple[float, float]] = {}
    for col in cols:
        if col not in df.columns:
            continue
        lo = df[col].quantile(lower_pct)
        hi = df[col].quantile(upper_pct)
        bounds[col] = (lo, hi)
        df[col] = df[col].clip(lo, hi)
        logger.debug(f"Winsorize {col}: [{lo:.4f}, {hi:.4f}]")
    return df, bounds


def apply_winsorize_bounds(df: pd.DataFrame, bounds: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


# ---------------------------------------------------------------------------
# Train / Val / Test Split
# ---------------------------------------------------------------------------

def compute_splits(
    n_days: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> Dict[str, np.ndarray]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    n_train = int(n_days * train_ratio)
    n_val = int(n_days * val_ratio)

    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_days)

    logger.info(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} days")
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def compute_rolling_folds(
    n_days: int,
    num_folds: int = 5,
    fold_train_extend: int = 252,
    fold_val_size: int = 126,
    fold_test_size: int = 252,
    initial_train_ratio: float = 0.70,
) -> List[Dict[str, np.ndarray]]:
    base_train_end = int(n_days * initial_train_ratio)
    folds = []
    for fold in range(num_folds):
        train_end = base_train_end + fold * fold_train_extend
        val_end = train_end + fold_val_size
        test_end = val_end + fold_test_size

        if test_end > n_days:
            logger.warning(f"Fold {fold}: insufficient data (need {test_end}, have {n_days}). Skipping.")
            break

        folds.append({
            "train": np.arange(0, train_end),
            "val": np.arange(train_end, val_end),
            "test": np.arange(val_end, test_end),
        })
        logger.info(
            f"Fold {fold}: train=0..{train_end-1}, val={train_end}..{val_end-1}, "
            f"test={val_end}..{test_end-1}"
        )

    return folds


# FIX: train.py imports create_rolling_folds (not compute_rolling_folds).
# Added alias.
create_rolling_folds = compute_rolling_folds


def save_splits(folds: List[Dict[str, np.ndarray]], path: str) -> None:
    serializable = [
        {k: v.tolist() for k, v in fold.items()}
        for fold in folds
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(serializable, f)
    logger.info(f"Saved {len(folds)} folds to {path}")


def load_splits(path: str) -> List[Dict[str, np.ndarray]]:
    with open(path) as f:
        raw = json.load(f)
    return [{k: np.array(v) for k, v in fold.items()} for fold in raw]
