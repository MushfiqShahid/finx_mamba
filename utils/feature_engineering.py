"""utils/feature_engineering.py — All 67 features per stock per timestep."""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

warnings.filterwarnings("ignore")

try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    logger.warning("ta library not available – some indicators will be NaN.")

try:
    from hmmlearn import hmm as hmmlearn_hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    logger.warning("hmmlearn not available – HMM regime feature will be zeros.")


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()

def _wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    return series.rolling(window).apply(lambda x: np.dot(x, weights), raw=True)

def _dema(series: pd.Series, window: int) -> pd.Series:
    e1 = _ema(series, window)
    e2 = _ema(e1, window)
    return 2 * e1 - e2

def _tema(series: pd.Series, window: int) -> pd.Series:
    e1 = _ema(series, window)
    e2 = _ema(e1, window)
    e3 = _ema(e2, window)
    return 3 * e1 - 3 * e2 + e3

def _ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 5 or np.std(x) < 1e-12:
        return np.nan
    x_dm = x - x.mean()
    y_dm = y - y.mean()
    denom = np.dot(x_dm, x_dm)
    if denom < 1e-12:
        return np.nan
    return float(np.dot(x_dm, y_dm) / denom)


def add_raw_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    return df

def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    df["sma_5"] = _sma(close, 5)
    df["sma_10"] = _sma(close, 10)
    df["sma_20"] = _sma(close, 20)
    df["sma_50"] = _sma(close, 50)
    df["sma_200"] = _sma(close, 200)
    df["ema_12"] = _ema(close, 12)
    df["ema_26"] = _ema(close, 26)
    df["dema_20"] = _dema(close, 20)
    df["tema_20"] = _tema(close, 20)
    df["wma_20"] = _wma(close, 20)
    return df

def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    if TA_AVAILABLE:
        df["rsi_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()
        macd_obj = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df["macd_line"] = macd_obj.macd()
        df["macd_signal"] = macd_obj.macd_signal()
        df["macd_histogram"] = macd_obj.macd_diff()
        stoch = ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)
        df["stochastic_k"] = stoch.stoch()
        df["stochastic_d"] = stoch.stoch_signal()
        df["williams_r"] = ta.momentum.WilliamsRIndicator(high, low, close, lbp=14).williams_r()
        df["roc_12"] = ta.momentum.ROCIndicator(close, window=12).roc()
        df["cci_20"] = ta.trend.CCIIndicator(high, low, close, window=20).cci()
        df["mfi_14"] = ta.volume.MFIIndicator(high, low, close, volume, window=14).money_flow_index()
    else:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-12)
        df["rsi_14"] = 100 - 100 / (1 + rs)
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        macd = ema12 - ema26
        signal = _ema(macd, 9)
        df["macd_line"] = macd
        df["macd_signal"] = signal
        df["macd_histogram"] = macd - signal
        low14 = low.rolling(14).min()
        high14 = high.rolling(14).max()
        k = 100 * (close - low14) / (high14 - low14 + 1e-12)
        df["stochastic_k"] = k
        df["stochastic_d"] = k.rolling(3).mean()
        df["williams_r"] = -100 * (high14 - close) / (high14 - low14 + 1e-12)
        df["roc_12"] = close.pct_change(12) * 100
        tp = (high + low + close) / 3
        df["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std() + 1e-12)
        df["mfi_14"] = pd.Series(np.nan, index=df.index)
    return df

def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]

    if TA_AVAILABLE:
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_middle"] = bb.bollinger_mavg()
        df["bb_lower"] = bb.bollinger_lband()
        df["bb_width"] = bb.bollinger_wband()
        df["atr_14"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()
        kc = ta.volatility.KeltnerChannel(high, low, close, window=20)
        df["kc_upper"] = kc.keltner_channel_hband()
        df["kc_lower"] = kc.keltner_channel_lband()
    else:
        sma20 = _sma(close, 20)
        std20 = close.rolling(20).std()
        df["bb_upper"] = sma20 + 2 * std20
        df["bb_middle"] = sma20
        df["bb_lower"] = sma20 - 2 * std20
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (sma20 + 1e-12)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr_14"] = tr.rolling(14).mean()
        ema20 = _ema(close, 20)
        atr20 = tr.rolling(20).mean()
        df["kc_upper"] = ema20 + 1.5 * atr20
        df["kc_lower"] = ema20 - 1.5 * atr20

    df["hv_30"] = close.pct_change().rolling(30).std() * np.sqrt(252)
    return df

def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    if TA_AVAILABLE:
        df["obv"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        df["adl"] = ta.volume.AccDistIndexIndicator(high, low, close, volume).acc_dist_index()
        df["cmf_20"] = ta.volume.ChaikinMoneyFlowIndicator(high, low, close, volume, window=20).chaikin_money_flow()
        df["force_index_13"] = ta.volume.ForceIndexIndicator(close, volume, window=13).force_index()
    else:
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        df["obv"] = obv
        clv = ((close - low) - (high - close)) / (high - low + 1e-12)
        df["adl"] = (clv * volume).cumsum()
        cmf_num = (clv * volume).rolling(20).sum()
        cmf_den = volume.rolling(20).sum()
        df["cmf_20"] = cmf_num / (cmf_den + 1e-12)
        df["force_index_13"] = (close.diff(1) * volume).ewm(span=13, adjust=False).mean()

    tp = (high + low + close) / 3
    df["vwap_20"] = (tp * volume).rolling(20).sum() / (volume.rolling(20).sum() + 1e-12)
    return df

def add_pattern_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["donchian_upper_20"] = high.rolling(20).max()
    df["donchian_lower_20"] = low.rolling(20).min()
    df["parabolic_sar"] = _parabolic_sar(high, low, close, step=0.02, max_step=0.2)
    df["ichimoku_tenkan_9"] = (high.rolling(9).max() + low.rolling(9).min()) / 2
    df["ichimoku_kijun_26"] = (high.rolling(26).max() + low.rolling(26).min()) / 2
    return df

def _parabolic_sar(high, low, close, step=0.02, max_step=0.2):
    n = len(close)
    sar = np.full(n, np.nan)
    if n < 2:
        return pd.Series(sar, index=close.index)
    bull = True
    af = step
    ep = low.iloc[0]
    sar[0] = high.iloc[0]
    for i in range(1, n):
        if bull:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            sar[i] = min(sar[i], low.iloc[i - 1], low.iloc[max(0, i - 2)])
            if low.iloc[i] < sar[i]:
                bull = False
                sar[i] = ep
                ep = low.iloc[i]
                af = step
            else:
                if high.iloc[i] > ep:
                    ep = high.iloc[i]
                    af = min(af + step, max_step)
        else:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            sar[i] = max(sar[i], high.iloc[i - 1], high.iloc[max(0, i - 2)])
            if high.iloc[i] > sar[i]:
                bull = True
                sar[i] = ep
                ep = high.iloc[i]
                af = step
            else:
                if low.iloc[i] < ep:
                    ep = low.iloc[i]
                    af = min(af + step, max_step)
    return pd.Series(sar, index=close.index)

def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    df["return_1d"] = close.pct_change(1)
    df["return_5d"] = close.pct_change(5)
    df["return_10d"] = close.pct_change(10)
    df["log_return_1d"] = np.log(close / close.shift(1))
    return df

def add_cross_stock_features(
    df: pd.DataFrame,
    all_dfs: Dict[str, pd.DataFrame],
    ticker: str,
    corr_window: int = 30,
    rs_window: int = 30,
    beta_window: int = 60,
    sector_window: int = 20,
    dispersion_window: int = 20,
    regime_lookback: int = 252,
) -> pd.DataFrame:
    other_tickers = [t for t in all_dfs if t != ticker]
    if len(other_tickers) == 0:
        other_tickers = list(all_dfs.keys())

    index_returns = pd.DataFrame({
        t: all_dfs[t]["close"].pct_change()
        for t in other_tickers
    }).mean(axis=1)

    stock_ret = df["close"].pct_change()

    df["rolling_corr_index_30"] = stock_ret.rolling(corr_window).corr(index_returns)

    stock_ret_30 = df["close"].pct_change(rs_window)
    idx_ret_30 = (1 + index_returns).rolling(rs_window).apply(lambda x: x.prod() - 1, raw=True)
    df["relative_strength_30"] = stock_ret_30 / (idx_ret_30.abs() + 1e-12)

    def rolling_beta(s_ret, idx_ret, window):
        betas = pd.Series(np.nan, index=s_ret.index)
        for i in range(window - 1, len(s_ret)):
            y = s_ret.iloc[i - window + 1: i + 1].values
            x = idx_ret.iloc[i - window + 1: i + 1].values
            mask = ~(np.isnan(y) | np.isnan(x))
            if mask.sum() >= 10:
                betas.iloc[i] = _ols_beta(y[mask], x[mask])
        return betas

    df["beta_60"] = rolling_beta(stock_ret, index_returns, beta_window)
    df["lead_lag_corr_1"] = stock_ret.rolling(corr_window).corr(index_returns.shift(1))
    df["lead_lag_corr_5"] = stock_ret.rolling(corr_window).corr(index_returns.shift(5))

    all_ret_20 = pd.DataFrame({
        t: all_dfs[t]["close"].pct_change(sector_window)
        for t in all_dfs
    })
    mean_ret_20 = all_ret_20.mean(axis=1)
    df["sector_relative_perf"] = df["close"].pct_change(sector_window) - mean_ret_20
    df["dispersion_20"] = all_ret_20.std(axis=1)

    daily_disp = all_ret_20.std(axis=1)
    pct75 = daily_disp.rolling(regime_lookback, min_periods=30).quantile(0.75)
    df["market_regime_indicator"] = (daily_disp > pct75).astype(float)

    return df

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    dates = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(df["date"])
    dow = dates.dayofweek.astype(float)
    month = dates.month.astype(float)
    quarter = dates.quarter.astype(float)

    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["quarter_indicator"] = (quarter - 1) / 3.0
    return df

def fit_hmm_regime(index_returns, n_components=3, covariance_type="full", n_iter=200):
    if not HMM_AVAILABLE:
        return None, 0
    X = index_returns.dropna().values.reshape(-1, 1)
    model = hmmlearn_hmm.GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=42,
    )
    model.fit(X)
    variances = [model.covars_[i][0, 0] for i in range(n_components)]
    high_vol_state = int(np.argmax(variances))
    logger.info(f"HMM fitted. High-vol state: {high_vol_state}, variance: {variances[high_vol_state]:.6f}")
    return model, high_vol_state

def apply_hmm_regime(df, hmm_model, high_vol_state, index_returns):
    if hmm_model is None:
        df["hmm_regime_prob"] = 0.0
        return df
    aligned_ret = index_returns.reindex(df.index).fillna(0.0)
    X = aligned_ret.values.reshape(-1, 1)
    try:
        proba = hmm_model.predict_proba(X)
        df["hmm_regime_prob"] = proba[:, high_vol_state]
    except Exception as e:
        logger.warning(f"HMM predict_proba failed: {e}. Using zeros.")
        df["hmm_regime_prob"] = 0.0
    return df

def add_additional_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    df["high_low_ratio"] = high / (low + 1e-12)
    df["close_open_ratio"] = close / (open_ + 1e-12)
    df["volume_sma_ratio"] = volume / (_sma(volume, 20) + 1e-12)
    df["price_position_in_range"] = (close - low) / (high - low + 1e-12)
    df["gap_open"] = (open_ - close.shift(1)) / (close.shift(1) + 1e-12)
    df["intraday_volatility"] = (high - low) / (open_ + 1e-12)
    return df


FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "sma_5", "sma_10", "sma_20", "sma_50", "sma_200",
    "ema_12", "ema_26", "dema_20", "tema_20", "wma_20",
    "rsi_14", "macd_line", "macd_signal", "macd_histogram",
    "stochastic_k", "stochastic_d", "williams_r",
    "roc_12", "cci_20", "mfi_14",
    "bb_upper", "bb_middle", "bb_lower", "bb_width",
    "atr_14", "kc_upper", "kc_lower", "hv_30",
    "obv", "vwap_20", "adl", "cmf_20", "force_index_13",
    "donchian_upper_20", "donchian_lower_20", "parabolic_sar",
    "ichimoku_tenkan_9", "ichimoku_kijun_26",
    "return_1d", "return_5d", "return_10d", "log_return_1d",
    "rolling_corr_index_30", "relative_strength_30", "beta_60",
    "lead_lag_corr_1", "lead_lag_corr_5",
    "sector_relative_perf", "dispersion_20", "market_regime_indicator",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "quarter_indicator",
    "hmm_regime_prob",
    "high_low_ratio", "close_open_ratio", "volume_sma_ratio",
    "price_position_in_range", "gap_open", "intraday_volatility",
]

assert len(FEATURE_COLUMNS) == 67, f"Expected 67 features, got {len(FEATURE_COLUMNS)}"


def compute_all_features(
    df: pd.DataFrame,
    all_dfs: Dict[str, pd.DataFrame] | None = None,
    ticker: str = "UNKNOWN",
    hmm_model=None,
    high_vol_state: int = 0,
    index_returns: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Compute all 67 features for a single stock.

    FIX: all_dfs and ticker made optional so main.py's single-arg call
    (compute_all_features(df)) works without crashing. Cross-stock features
    will be zero if all_dfs is not provided.
    """
    df = df.copy()

    # Ensure date-indexed (required for temporal features)
    if "date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index("date")

    df = add_raw_ohlcv(df)
    df = add_trend_indicators(df)
    df = add_momentum_indicators(df)
    df = add_volatility_indicators(df)
    df = add_volume_indicators(df)
    df = add_pattern_indicators(df)
    df = add_returns(df)

    if all_dfs is not None and len(all_dfs) > 0:
        df = add_cross_stock_features(df, all_dfs, ticker)
    else:
        # Fill cross-stock features with NaN (will be zero-filled later)
        cross_cols = [
            "rolling_corr_index_30", "relative_strength_30", "beta_60",
            "lead_lag_corr_1", "lead_lag_corr_5",
            "sector_relative_perf", "dispersion_20", "market_regime_indicator",
        ]
        for c in cross_cols:
            df[c] = np.nan

    df = add_temporal_features(df)

    if index_returns is not None:
        df = apply_hmm_regime(df, hmm_model, high_vol_state, index_returns)
    else:
        df["hmm_regime_prob"] = 0.0

    df = add_additional_features(df)

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        logger.warning(f"{ticker}: missing feature columns: {missing}. Filling with NaN.")
        for c in missing:
            df[c] = np.nan

    return df[FEATURE_COLUMNS]


def compute_index_returns(all_dfs: Dict[str, pd.DataFrame]) -> pd.Series:
    returns = pd.DataFrame({
        t: df["close"].pct_change()
        for t, df in all_dfs.items()
    })
    return returns.mean(axis=1)
