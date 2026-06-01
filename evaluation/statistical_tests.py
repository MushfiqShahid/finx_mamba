"""evaluation/statistical_tests.py — Diebold-Mariano, Wilcoxon, Friedman-Nemenyi."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats


# ---------------------------------------------------------------------------
# Diebold-Mariano Test
# ---------------------------------------------------------------------------

def diebold_mariano_test(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    h: int = 1,
) -> Tuple[float, float]:
    """Diebold-Mariano test for equal predictive accuracy.

    Uses squared error loss differential with HAC (Newey-West) variance.

    Args:
        errors_a: Forecast errors from model A (T,).
        errors_b: Forecast errors from model B (T,).
        h: Forecast horizon (used to determine HAC lag truncation).

    Returns:
        (dm_statistic, p_value)
    """
    d = errors_a ** 2 - errors_b ** 2  # loss differential
    T = len(d)
    mean_d = np.mean(d)

    # Newey-West HAC variance with lags = h - 1
    max_lag = max(0, h - 1)

    # Compute HAC variance
    gamma_0 = np.var(d, ddof=1)
    hac_var = gamma_0
    for lag in range(1, max_lag + 1):
        gamma_l = np.mean((d[lag:] - mean_d) * (d[:-lag] - mean_d))
        weight = 1 - lag / (max_lag + 1)  # Bartlett kernel
        hac_var += 2 * weight * gamma_l

    # DM statistic
    if hac_var <= 0 or T == 0:
        return 0.0, 1.0

    dm_stat = mean_d / np.sqrt(hac_var / T)
    p_value = 2 * stats.norm.sf(abs(dm_stat))  # two-sided

    return float(dm_stat), float(p_value)


def dm_test_matrix(
    model_errors: Dict[str, np.ndarray],
    h: int = 1,
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> pd.DataFrame:
    """Compute pairwise DM test p-values.

    Args:
        model_errors: Dict mapping model_name -> error array (T,).
        h: Forecast horizon.
        alpha: Significance level.
        bonferroni: Apply Bonferroni correction.

    Returns:
        DataFrame of p-values with model names as index/columns.
    """
    model_names = list(model_errors.keys())
    n_models = len(model_names)
    n_comparisons = n_models * (n_models - 1) // 2 if bonferroni else 1

    pvalues = pd.DataFrame(np.nan, index=model_names, columns=model_names)

    for i, name_a in enumerate(model_names):
        for j, name_b in enumerate(model_names):
            if i == j:
                pvalues.loc[name_a, name_b] = 1.0
            elif i < j:
                _, p = diebold_mariano_test(
                    model_errors[name_a],
                    model_errors[name_b],
                    h=h,
                )
                # Bonferroni correction
                if bonferroni:
                    p = min(1.0, p * n_comparisons)
                pvalues.loc[name_a, name_b] = p
                pvalues.loc[name_b, name_a] = p

    return pvalues


# ---------------------------------------------------------------------------
# Wilcoxon Signed-Rank Test
# ---------------------------------------------------------------------------

def wilcoxon_test(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
) -> Tuple[float, float]:
    """Wilcoxon signed-rank test on per-day absolute errors.

    Args:
        errors_a: |errors| from model A (T,).
        errors_b: |errors| from model B (T,).

    Returns:
        (statistic, p_value)
    """
    d = np.abs(errors_a) - np.abs(errors_b)
    d = d[~np.isnan(d)]
    if len(d) < 5:
        return np.nan, 1.0
    try:
        stat, p = stats.wilcoxon(d, alternative="two-sided")
        return float(stat), float(p)
    except Exception:
        return np.nan, 1.0


# ---------------------------------------------------------------------------
# Friedman + Nemenyi Post-Hoc
# ---------------------------------------------------------------------------

def friedman_nemenyi_test(
    results_matrix: np.ndarray,
    model_names: List[str],
    alpha: float = 0.05,
) -> Dict:
    """Friedman test + Nemenyi post-hoc for model ranking.

    Args:
        results_matrix: Shape (n_datasets, n_models) — e.g. MAE per (stock, horizon).
        model_names: List of model names.
        alpha: Significance level.

    Returns:
        Dict with Friedman p-value and Nemenyi pairwise p-values.
    """
    try:
        from scipy.stats import friedmanchisquare
        n_datasets, n_models = results_matrix.shape
        model_cols = [results_matrix[:, i] for i in range(n_models)]
        f_stat, f_p = friedmanchisquare(*model_cols)
    except Exception as e:
        logger.warning(f"Friedman test failed: {e}")
        return {"friedman_stat": np.nan, "friedman_p": np.nan}

    result = {"friedman_stat": float(f_stat), "friedman_p": float(f_p)}

    if f_p < alpha:
        # Nemenyi post-hoc
        try:
            import scikit_posthocs as sp
            df = pd.DataFrame(results_matrix, columns=model_names)
            nemenyi_p = sp.posthoc_nemenyi_friedman(df)
            result["nemenyi_pvalues"] = nemenyi_p
        except ImportError:
            logger.warning("scikit_posthocs not available; Nemenyi test skipped.")
        except Exception as e:
            logger.warning(f"Nemenyi test failed: {e}")

    return result


def run_all_statistical_tests(
    predictions: Dict[str, np.ndarray],  # model_name -> (T, N, K)
    targets: np.ndarray,                  # (T, N, K)
    model_names: List[str],
    horizons: List[int] = [1, 5, 10, 21],
    stock_names: Optional[List[str]] = None,
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> Dict:
    """Run all statistical tests for all models.

    Returns comprehensive test results dict.
    """
    T, N, K = targets.shape
    if stock_names is None:
        stock_names = [f"stock_{i}" for i in range(N)]

    results = {}

    for k_idx, h in enumerate(horizons):
        h_results = {}

        # Compute errors for each model
        model_errors = {}
        for mname in model_names:
            if mname in predictions:
                pred = predictions[mname][:, :, k_idx].flatten()
                true = targets[:, :, k_idx].flatten()
                model_errors[mname] = pred - true

        # DM test matrix
        if len(model_errors) >= 2:
            dm_p = dm_test_matrix(model_errors, h=h, alpha=alpha, bonferroni=bonferroni)
            h_results["dm_pvalues"] = dm_p

        # Wilcoxon for proposed vs each baseline
        if "proposed" in model_errors:
            wilcoxon_results = {}
            for mname in model_names:
                if mname != "proposed" and mname in model_errors:
                    stat, p = wilcoxon_test(model_errors["proposed"], model_errors[mname])
                    if bonferroni:
                        p = min(1.0, p * max(1, len(model_names) - 1))
                    wilcoxon_results[mname] = {"statistic": stat, "p_value": p}
            h_results["wilcoxon"] = wilcoxon_results

        # Friedman-Nemenyi across (stock × horizon) cells
        # Build results matrix: rows=stocks, cols=models
        mae_matrix = np.zeros((N, len(model_names)))
        for n in range(N):
            for m_idx, mname in enumerate(model_names):
                if mname in predictions:
                    pred_k = predictions[mname][:, n, k_idx]
                    true_k = targets[:, n, k_idx]
                    mask = ~(np.isnan(pred_k) | np.isnan(true_k))
                    if mask.sum() == 0:
                        mae_matrix[n, m_idx] = np.nan
                    else:
                        mae_matrix[n, m_idx] = np.mean(np.abs(pred_k[mask] - true_k[mask]))

        valid_rows = ~np.any(np.isnan(mae_matrix), axis=1)
        if valid_rows.sum() >= 2:
            friedman_res = friedman_nemenyi_test(mae_matrix[valid_rows], model_names, alpha=alpha)
        else:
            friedman_res = {"friedman_stat": np.nan, "friedman_p": np.nan}
        h_results["friedman_nemenyi"] = friedman_res

        results[f"horizon_{h}"] = h_results

    return results
