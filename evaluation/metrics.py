"""evaluation/metrics.py — All evaluation metrics.

Groups:
  - Regression: MAE, RMSE, MAPE, sMAPE, R², Theil's U
  - Directional: DA, MCC
  - Financial: Sharpe, MaxDD, Annualized Return, Calmar
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import matthews_corrcoef, r2_score


# ---------------------------------------------------------------------------
# Regression metrics (in original price space after inverse transform)
# ---------------------------------------------------------------------------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error."""
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / (np.abs(y_true[mask]) + eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² (coefficient of determination)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1 - ss_res / ss_tot)


def theils_u(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Theil's U statistic.

    U = sqrt(mean((y - ŷ)²)) / (sqrt(mean(y²)) + sqrt(mean(ŷ²)))
    """
    num = np.sqrt(np.mean((y_true - y_pred) ** 2))
    denom = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2)) + eps
    return float(num / denom)


# ---------------------------------------------------------------------------
# Directional metrics
# ---------------------------------------------------------------------------

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, reference: Optional[np.ndarray] = None) -> float:
    """Fraction of correctly predicted price directions.

    Args:
        y_true: Future returns or price changes.
        y_pred: Predicted returns.
        reference: Optional reference level (e.g. price at time t).
                   If None, direction is sign of the value itself.

    Returns:
        Directional accuracy in [0, 1].
    """
    if reference is not None:
        true_dir = np.sign(y_true - reference)
        pred_dir = np.sign(y_pred - reference)
    else:
        true_dir = np.sign(y_true)
        pred_dir = np.sign(y_pred)

    mask = true_dir != 0
    if mask.sum() == 0:
        return 0.5
    return float(np.mean(true_dir[mask] == pred_dir[mask]))


def mcc_direction(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews Correlation Coefficient for directional prediction."""
    true_dir = (np.sign(y_true) > 0).astype(int)
    pred_dir = (np.sign(y_pred) > 0).astype(int)
    try:
        return float(matthews_corrcoef(true_dir, pred_dir))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Financial metrics (strategy: go long if pred > 0, else flat)
# ---------------------------------------------------------------------------

def compute_strategy_returns(
    actual_returns: np.ndarray,
    predicted_returns: np.ndarray,
) -> np.ndarray:
    """Simple long-only strategy returns.

    Long on day t+1 if predicted return > 0, else flat (0).

    Args:
        actual_returns: Actual daily returns (T,).
        predicted_returns: Predicted daily returns (T,).

    Returns:
        Strategy daily returns (T,).
    """
    signal = (predicted_returns > 0).astype(float)  # 1 = long, 0 = flat
    return signal * actual_returns


def sharpe_ratio(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Annualized Sharpe ratio."""
    std = np.std(returns)
    if std < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * np.mean(returns) / std)


def max_drawdown(returns: np.ndarray) -> float:
    """Maximum drawdown from cumulative returns."""
    cum_ret = np.cumprod(1 + returns)
    cum_max = np.maximum.accumulate(cum_ret)
    drawdowns = (cum_ret - cum_max) / (cum_max + 1e-12)
    return float(drawdowns.min())


def annualized_return(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Annualized geometric return."""
    n = len(returns)
    if n == 0:
        return 0.0
    cum = np.prod(1 + returns)
    return float(cum ** (periods_per_year / n) - 1)


def calmar_ratio(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Calmar ratio = annualized return / |max drawdown|."""
    ann_ret = annualized_return(returns, periods_per_year)
    mdd = abs(max_drawdown(returns))
    if mdd < 1e-12:
        return 0.0
    return float(ann_ret / mdd)


# ---------------------------------------------------------------------------
# Master evaluation function
# ---------------------------------------------------------------------------

def inverse_transform_log_returns(
    log_returns_pred: np.ndarray,
    log_returns_true: np.ndarray,
    price_at_t: np.ndarray,
) -> tuple:
    """Convert log-return predictions back to price space.

    Args:
        log_returns_pred: Predicted log returns (T, N, K).
        log_returns_true: True log returns (T, N, K).
        price_at_t: Prices at anchor time t (T, N).

    Returns:
        (prices_pred, prices_true) both (T, N, K).
    """
    T, N, K = log_returns_pred.shape
    prices_pred = np.zeros_like(log_returns_pred)
    prices_true = np.zeros_like(log_returns_true)
    for k in range(K):
        prices_pred[:, :, k] = price_at_t * np.exp(log_returns_pred[:, :, k])
        prices_true[:, :, k] = price_at_t * np.exp(log_returns_true[:, :, k])
    return prices_pred, prices_true


def evaluate_all_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    horizons: list = [1, 5, 10, 21],
    stock_names: Optional[list] = None,
) -> Dict:
    """Compute all metrics for all stocks and horizons.

    Args:
        y_pred: Predictions (T, N, K).
        y_true: Targets (T, N, K).
        horizons: Horizon values for labeling.
        stock_names: Optional stock names.

    Returns:
        Nested dict: {stock: {horizon: {metric: value}}}.
    """
    T, N, K = y_pred.shape
    if stock_names is None:
        stock_names = [f"stock_{i}" for i in range(N)]

    results = {}
    for n in range(N):
        results[stock_names[n]] = {}
        for k, h in enumerate(horizons):
            pred_k = y_pred[:, n, k]
            true_k = y_true[:, n, k]

            # Remove NaN samples
            mask = ~(np.isnan(pred_k) | np.isnan(true_k))
            pred_k, true_k = pred_k[mask], true_k[mask]

            if len(pred_k) == 0:
                results[stock_names[n]][h] = {}
                continue

            # Strategy returns
            strat_ret = compute_strategy_returns(true_k, pred_k)

            results[stock_names[n]][h] = {
                "mae": mae(true_k, pred_k),
                "rmse": rmse(true_k, pred_k),
                "mape": mape(true_k, pred_k),
                "smape": smape(true_k, pred_k),
                "r2": r2(true_k, pred_k),
                "theils_u": theils_u(true_k, pred_k),
                "directional_accuracy": directional_accuracy(true_k, pred_k),
                "mcc": mcc_direction(true_k, pred_k),
                "sharpe": sharpe_ratio(strat_ret),
                "max_drawdown": max_drawdown(strat_ret),
                "annualized_return": annualized_return(strat_ret),
                "calmar": calmar_ratio(strat_ret),
            }

    return results
