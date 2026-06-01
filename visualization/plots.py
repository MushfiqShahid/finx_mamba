"""visualization/plots.py — Publication-quality figures for MS-DGSTMamba-XAI.

Generates all 11 figure types required for journal submission:
  1.  pred_vs_actual     — Predicted vs actual returns
  2.  residuals          — Residual distribution
  3.  shap_bar           — SHAP mean |value| bar chart
  4.  correlation_heatmap — Feature correlation heatmap
  5.  training_curves    — Loss + metrics vs epoch
  6.  dare_attention     — DARE attention heatmap (wrapper)
  7.  wavelet_decomp     — Per-scale wavelet energies
  8.  rolling_rmse       — Rolling-window RMSE over time
  9.  model_comparison   — Bar chart of model metrics
  10. mamba_attribution  — Per-timestep Mamba attribution heatmap
  11. plot_all           — Convenience function calling all of the above
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.ticker import MaxNLocator
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

from loguru import logger

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

_COLORS = [
    "#2E86AB", "#A23B72", "#F18F01", "#C73E1D",
    "#3B1F2B", "#44BBA4", "#E94F37", "#393E41",
    "#F5A623", "#7ED321",
]
_FIGSIZE_SINGLE = (8, 5)
_FIGSIZE_WIDE   = (12, 5)
_FIGSIZE_LARGE  = (10, 8)
_DPI = 150


def _savefig(fig: "plt.Figure", path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p), dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved figure: {p}")


def _check_mpl() -> bool:
    if not MPL_AVAILABLE:
        logger.error("matplotlib not available. Skipping figure.")
        return False
    return True


# ---------------------------------------------------------------------------
# 1. Predicted vs Actual
# ---------------------------------------------------------------------------

def plot_pred_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
    horizon_labels: Optional[List[str]] = None,
    stock_idx: int = 0,
    title: str = "Predicted vs Actual Log-Returns",
) -> None:
    """Line plot of predicted vs actual returns for one stock across horizons.

    Args:
        y_true: (T, N, K) ground-truth.
        y_pred: (T, N, K) predictions.
        output_path: File path.
        horizon_labels: Labels for each horizon.
        stock_idx: Which stock to visualise.
    """
    if not _check_mpl():
        return
    if horizon_labels is None:
        horizon_labels = ["h=1", "h=5", "h=10", "h=21"]

    K = y_true.shape[-1]
    fig, axes = plt.subplots(2, 2, figsize=_FIGSIZE_LARGE, sharex=False)
    axes = axes.flatten()
    T = y_true.shape[0]
    x = np.arange(T)

    for k in range(min(K, 4)):
        ax = axes[k]
        ax.plot(x, y_true[:, stock_idx, k], label="Actual", color="#2E86AB", linewidth=1.2)
        ax.plot(x, y_pred[:, stock_idx, k], label="Predicted", color="#C73E1D",
                linewidth=1.2, linestyle="--")
        ax.set_title(horizon_labels[k], fontsize=10)
        ax.set_xlabel("Time step")
        ax.set_ylabel("Log-return")
        ax.legend(fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 2. Residuals
# ---------------------------------------------------------------------------

def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
    horizon_labels: Optional[List[str]] = None,
) -> None:
    """Histogram of residuals per horizon with KDE overlay."""
    if not _check_mpl():
        return
    if horizon_labels is None:
        horizon_labels = ["h=1", "h=5", "h=10", "h=21"]

    from scipy.stats import gaussian_kde  # type: ignore

    K = y_true.shape[-1]
    fig, axes = plt.subplots(1, K, figsize=_FIGSIZE_WIDE)
    if K == 1:
        axes = [axes]

    for k in range(K):
        ax = axes[k]
        res = (y_pred[:, :, k] - y_true[:, :, k]).flatten()
        res = res[~np.isnan(res)]
        ax.hist(res, bins=60, density=True, alpha=0.6, color=_COLORS[k], label="Residual")
        try:
            kde = gaussian_kde(res)
            xlin = np.linspace(res.min(), res.max(), 300)
            ax.plot(xlin, kde(xlin), color="black", linewidth=1.5, label="KDE")
        except Exception:
            pass
        ax.axvline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(horizon_labels[k], fontsize=9)
        ax.set_xlabel("Residual")
        if k == 0:
            ax.set_ylabel("Density")
        ax.legend(fontsize=7)

    fig.suptitle("Residual Distributions", fontsize=12)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 3. SHAP Bar Chart
# ---------------------------------------------------------------------------

def plot_shap_bar(
    feature_names: Sequence[str],
    mean_abs_shap: np.ndarray,
    output_path: str,
    top_k: int = 20,
    title: str = "SHAP Feature Importance (Mean |SHAP|)",
) -> None:
    """Horizontal bar chart of top-k features by SHAP importance."""
    if not _check_mpl():
        return

    idx = np.argsort(mean_abs_shap)[::-1][:top_k]
    names = [feature_names[i] for i in idx]
    vals = mean_abs_shap[idx]

    fig, ax = plt.subplots(figsize=(9, max(4, top_k * 0.35)))
    bars = ax.barh(range(top_k), vals[::-1], color=_COLORS[0], alpha=0.85, edgecolor="white")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 4. Correlation Heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(
    features: np.ndarray,
    feature_names: Sequence[str],
    output_path: str,
    top_k: int = 30,
    title: str = "Feature Correlation Matrix",
) -> None:
    """Heatmap of Pearson correlations among top-k features by variance."""
    if not _check_mpl():
        return

    T, N, L, F = features.shape
    flat = features.reshape(-1, F)
    flat = flat[~np.isnan(flat).any(axis=1)]
    variances = flat.var(axis=0)
    idx = np.argsort(variances)[::-1][:top_k]
    sub = flat[:, idx]
    names = [feature_names[i] for i in idx]

    corr = np.corrcoef(sub.T)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_xticks(range(top_k))
    ax.set_yticks(range(top_k))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_title(title)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 5. Training Curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: str,
    title: str = "Training Curves",
) -> None:
    """Plot train/val loss and metric curves from training history dict.

    Args:
        history: keys like 'train_loss', 'val_loss', 'val_mae', etc.
    """
    if not _check_mpl():
        return

    loss_keys = [k for k in history if "loss" in k]
    metric_keys = [k for k in history if "loss" not in k]

    n_panels = (1 if loss_keys else 0) + (1 if metric_keys else 0)
    if n_panels == 0:
        logger.warning("No history keys to plot.")
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
    if n_panels == 1:
        axes = [axes]

    panel = 0
    if loss_keys:
        ax = axes[panel]
        for i, key in enumerate(loss_keys):
            ax.plot(history[key], label=key, color=_COLORS[i % len(_COLORS)])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        panel += 1

    if metric_keys:
        ax = axes[panel]
        for i, key in enumerate(metric_keys):
            ax.plot(history[key], label=key, color=_COLORS[i % len(_COLORS)])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric")
        ax.set_title("Metrics")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 6. DARE Attention Heatmap (wrapper)
# ---------------------------------------------------------------------------

def plot_dare_attention(
    attention_matrix: np.ndarray,
    stock_names: List[str],
    output_path: str,
    title: str = "DARE Attention Matrix",
) -> None:
    """Standalone heatmap wrapper for DARE attention (N×N)."""
    if not _check_mpl():
        return
    N = len(stock_names)
    fig, ax = plt.subplots(figsize=(max(6, N * 0.7), max(5, N * 0.6)))
    im = ax.imshow(attention_matrix, cmap="viridis", aspect="auto", vmin=0)
    plt.colorbar(im, ax=ax, label="Attention weight")
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(stock_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(stock_names, fontsize=8)
    ax.set_xlabel("Key stock")
    ax.set_ylabel("Query stock")
    ax.set_title(title)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 7. Wavelet Decomposition
# ---------------------------------------------------------------------------

def plot_wavelet_decomposition(
    signal: np.ndarray,
    output_path: str,
    wavelet: str = "db4",
    levels: int = 4,
    title: str = "Wavelet Decomposition",
) -> None:
    """Plot approximation + detail coefficients per level.

    Args:
        signal: 1-D time series (T,).
        wavelet: PyWavelets wavelet name.
        levels: Number of decomposition levels.
    """
    if not _check_mpl():
        return

    try:
        import pywt  # type: ignore
    except ImportError:
        # Fallback: just plot the raw signal and skip decomposition
        fig, ax = plt.subplots(figsize=_FIGSIZE_SINGLE)
        ax.plot(signal)
        ax.set_title(f"{title} (pywt not available)")
        _savefig(fig, output_path)
        return

    coeffs = pywt.wavedec(signal, wavelet, level=levels)  # [cA_n, cD_n, ..., cD_1]
    n_panels = len(coeffs)
    labels = [f"Approx L{levels}"] + [f"Detail L{levels - i}" for i in range(n_panels - 1)]

    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 2.5 * n_panels), sharex=False)
    for i, (coeff, label, ax) in enumerate(zip(coeffs, labels, axes)):
        ax.plot(coeff, color=_COLORS[i % len(_COLORS)], linewidth=0.8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(True, alpha=0.3)
        if i == n_panels - 1:
            ax.set_xlabel("Coefficient index")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 8. Rolling RMSE
# ---------------------------------------------------------------------------

def plot_rolling_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str,
    window: int = 20,
    horizon_labels: Optional[List[str]] = None,
    title: str = "Rolling RMSE over Time",
) -> None:
    """Rolling-window RMSE for each horizon, averaged over stocks."""
    if not _check_mpl():
        return
    if horizon_labels is None:
        horizon_labels = ["h=1", "h=5", "h=10", "h=21"]

    T, N, K = y_true.shape
    fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

    for k in range(K):
        se = (y_pred[:, :, k] - y_true[:, :, k]) ** 2  # (T, N)
        mse = se.mean(axis=1)                            # (T,)
        rolling = np.array([
            np.sqrt(mse[max(0, t - window) : t + 1].mean())
            for t in range(T)
        ])
        ax.plot(rolling, label=horizon_labels[k], color=_COLORS[k])

    ax.set_xlabel("Time step")
    ax.set_ylabel(f"RMSE (window={window})")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 9. Model Comparison
# ---------------------------------------------------------------------------

def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    output_path: str,
    metric: str = "mae",
    horizon_label: str = "h=1",
    title: Optional[str] = None,
) -> None:
    """Grouped bar chart comparing models on a given metric.

    Args:
        results: {model_name: {metric_name: value}}.
        metric: Which metric to plot.
        horizon_label: Subtitle label.
    """
    if not _check_mpl():
        return

    models = list(results.keys())
    vals = [results[m].get(metric, float("nan")) for m in models]
    is_nan = [np.isnan(v) for v in vals]

    fig, ax = plt.subplots(figsize=_FIGSIZE_SINGLE)
    colors = [_COLORS[i % len(_COLORS)] for i in range(len(models))]
    # Highlight our model
    colors[0] = "#C73E1D"

    bars = ax.bar(models, vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_ylabel(metric.upper())
    ax.set_xlabel("Model")
    ax.set_title(title or f"Model Comparison — {metric.upper()} ({horizon_label})")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    for bar, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0005,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 10. Mamba Attribution (per-timestep)
# ---------------------------------------------------------------------------

def plot_mamba_attribution(
    attributions: np.ndarray,
    output_path: str,
    stock_names: Optional[List[str]] = None,
    feature_names: Optional[List[str]] = None,
    top_features: int = 10,
    title: str = "Mamba State Attribution (IG)",
) -> None:
    """Heatmap of IG attributions aggregated over stocks — (L × top_F).

    Args:
        attributions: (T, N, L, F) attribution array.
        stock_names: N stock names (for label).
        feature_names: F feature names.
        top_features: Show only top-F features.
    """
    if not _check_mpl():
        return

    # Mean over samples and stocks → (L, F)
    mean_attr = np.abs(attributions).mean(axis=(0, 1))  # (L, F)
    F = mean_attr.shape[1]

    # Top features by total attribution
    total_attr = mean_attr.mean(axis=0)
    top_idx = np.argsort(total_attr)[::-1][:top_features]
    sub = mean_attr[:, top_idx]
    labels = [feature_names[i] for i in top_idx] if feature_names else [str(i) for i in top_idx]

    fig, ax = plt.subplots(figsize=(max(8, top_features * 0.6), max(5, sub.shape[0] * 0.15)))
    im = ax.imshow(sub.T, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Mean |IG|")
    ax.set_yticks(range(top_features))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Lookback timestep")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    plt.tight_layout()
    _savefig(fig, output_path)


# ---------------------------------------------------------------------------
# 11. Convenience: plot_all
# ---------------------------------------------------------------------------

def plot_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    shap_results: Optional[Dict[str, Any]],
    ig_results: Optional[Dict[str, Any]],
    attention_matrix: Optional[np.ndarray],
    stock_names: List[str],
    feature_names: List[str],
    training_history: Optional[Dict[str, List[float]]],
    model_comparison_results: Optional[Dict[str, Dict[str, float]]],
    output_dir: str = "outputs/figures",
    horizons: Optional[List[str]] = None,
) -> None:
    """Generate all figures and save to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if horizons is None:
        horizons = ["h=1", "h=5", "h=10", "h=21"]

    logger.info("Generating all figures...")

    # 1. Pred vs actual
    plot_pred_vs_actual(
        y_true, y_pred,
        str(out / "pred_vs_actual.png"),
        horizon_labels=horizons,
    )

    # 2. Residuals
    plot_residuals(y_true, y_pred, str(out / "residuals.png"), horizon_labels=horizons)

    # 3. SHAP
    if shap_results is not None:
        plot_shap_bar(
            shap_results["feature_names"],
            shap_results["mean_abs_shap"],
            str(out / "shap_bar.png"),
        )

    # 4. Correlation heatmap (need raw features — skip if not provided)

    # 5. Training curves
    if training_history:
        plot_training_curves(training_history, str(out / "training_curves.png"))

    # 6. DARE attention
    if attention_matrix is not None:
        plot_dare_attention(attention_matrix, stock_names, str(out / "dare_attention.png"))

    # 8. Rolling RMSE
    plot_rolling_rmse(y_true, y_pred, str(out / "rolling_rmse.png"), horizon_labels=horizons)

    # 9. Model comparison
    if model_comparison_results:
        plot_model_comparison(
            model_comparison_results, str(out / "model_comparison.png"), metric="mae"
        )

    # 10. Mamba attribution
    if ig_results is not None and "attributions" in ig_results:
        plot_mamba_attribution(
            ig_results["attributions"],
            str(out / "mamba_attribution.png"),
            feature_names=list(feature_names),
        )

    logger.info(f"All figures saved to {out}")
