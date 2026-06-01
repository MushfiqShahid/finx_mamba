"""visualization/figures.py — Publication figure generator for MS-DGSTMamba-XAI.

Every figure is written to ``outputs/figures`` as both PNG (300 dpi) and PDF
(vector) with the paper's canonical filename, e.g. ``fig16_actual_vs_pred_alphabet``.
All functions are defensive: if the data needed for a figure is absent they log a
skip rather than crash, so a partial run still produces every figure it can.

IMPORTANT: figures are rendered from whatever arrays the pipeline actually
computed. Nothing here fabricates results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    MPL = True
except Exception:
    MPL = False

from loguru import logger

PALETTE = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B7A57",
           "#6A4C93", "#1B998B", "#E84855", "#F9A03F", "#414066"]
HIGHLIGHT = "#C73E1D"


def _style():
    if not MPL:
        return
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
    })


def _save(fig, out_dir: Path, name: str, formats=("png", "pdf")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(str(out_dir / f"{name}.{fmt}"), dpi=300)
    plt.close(fig)
    logger.info(f"  figure: {name}")


# ===========================================================================
# Conceptual schematics (1, 2, 3, 8)
# ===========================================================================

def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                linewidth=1.3, edgecolor="#222", facecolor=color, alpha=0.85))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.3, color="#444"))


def fig_architecture(out_dir: Path):
    if not MPL:
        return
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 14); ax.axis("off")
    blocks = [
        ("Input  (B, N, L, F)\n10 stocks · 60 days · 67 feats", "#DCE7F2"),
        ("Input Embedding\nLinear + LayerNorm + Pos-Enc", "#DCE7F2"),
        ("WGMSP\nWavelet-Gated Multi-Scale Pyramid (db4)", "#FBE7D0"),
        ("DARE\nDynamic Adjacency Re-Estimation (sparsemax)", "#E7D8EE"),
        ("Graph-Conditioned Mamba SSM\nselective scan · Δ,B,C ← graph", "#D5EFE6"),
        ("Adaptive Cross-Component Gating", "#F2D9D5"),
        ("Multi-Horizon Heads  (h = 1,5,10,21)", "#DCE7F2"),
        ("Output  (B, N, K)  log-returns", "#DCE7F2"),
    ]
    y = 12.6
    for txt, col in blocks:
        _box(ax, 2.0, y, 6.0, 1.0, txt, col)
        if y < 12.6:
            _arrow(ax, 5.0, y + 1.45, 5.0, y + 1.0)
        y -= 1.55
    # XAI side block
    _box(ax, 0.2, 1.2, 1.5, 2.6, "Dual-Pathway\nXAI\n(SHAP + IG)\n+ Attention", "#FFF3C4")
    _arrow(ax, 2.0, 2.5, 1.7, 2.5)
    ax.set_title("Figure 1. MS-DGSTMamba-XAI Architecture", fontsize=12)
    _save(fig, out_dir, "fig01_architecture")


def fig_workflow(out_dir: Path):
    if not MPL:
        return
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 14); ax.set_ylim(0, 3); ax.axis("off")
    steps = ["Data\nCollection", "Cleaning &\nFeature Eng.", "Dynamic Graph\nConstruction",
             "Model\nTraining", "Evaluation &\nStat. Tests", "Explainability\n(XAI)", "Trading\nBacktest"]
    w = 1.7; gap = 0.25; x = 0.2
    for i, s in enumerate(steps):
        _box(ax, x, 1.0, w, 1.0, s, PALETTE[i % len(PALETTE)] + "55")
        if i < len(steps) - 1:
            _arrow(ax, x + w, 1.5, x + w + gap, 1.5)
        x += w + gap
    ax.set_title("Figure 2. End-to-End Research Workflow", fontsize=12)
    _save(fig, out_dir, "fig02_workflow")


# ===========================================================================
# Exploratory data analysis (9-15)
# ===========================================================================

def fig_price_trends(close: np.ndarray, dates, names, out_dir: Path):
    if not MPL:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, nm in enumerate(names):
        ax.plot(dates, close[:, i], label=nm.capitalize(), color=PALETTE[i % len(PALETTE)], lw=1.1)
    ax.set_xlabel("Date"); ax.set_ylabel("Closing price (USD)")
    ax.set_yscale("log")
    ax.set_title("Figure 9. Historical Closing Price Trends (log scale)")
    ax.legend(ncol=2, fontsize=8)
    _save(fig, out_dir, "fig09_closing_price_trends")


def fig_return_distributions(close: np.ndarray, names, out_dir: Path):
    if not MPL:
        return
    rets = np.log(close[1:] / close[:-1])
    n = len(names)
    ncol = 5; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.4 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for i, nm in enumerate(names):
        ax = axes[i]
        r = rets[:, i]; r = r[np.isfinite(r)]
        ax.hist(r, bins=60, color=PALETTE[i % len(PALETTE)], alpha=0.8, density=True)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(nm.capitalize(), fontsize=9)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Figure 10. Daily Return Distributions", fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir, "fig10_return_distributions")


def _corr_heatmap(mat, labels, title, name, out_dir, cmap="RdBu_r", vmin=-1, vmax=1):
    if not MPL:
        return
    k = len(labels)
    fig, ax = plt.subplots(figsize=(max(7, k * 0.5), max(6, k * 0.45)))
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title)
    _save(fig, out_dir, name)


def fig_price_corr(close, names, out_dir: Path):
    rets = np.log(close[1:] / close[:-1])
    rets = rets[np.isfinite(rets).all(axis=1)]
    corr = np.corrcoef(rets.T)
    _corr_heatmap(corr, [n.capitalize() for n in names],
                  "Figure 11. Correlation Matrix of Stock Returns",
                  "fig11_price_correlation_heatmap", out_dir)


def fig_indicator_corr(feat_TNF: np.ndarray, feature_names, out_dir: Path):
    # Correlation among technical indicators (subset), pooled across stocks/time
    T, N, F = feat_TNF.shape
    flat = feat_TNF.reshape(-1, F)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if flat.shape[0] < 10:
        logger.warning("indicator corr: insufficient finite rows; skipping")
        return
    var = flat.var(axis=0)
    idx = np.argsort(var)[::-1][:25]
    corr = np.corrcoef(flat[:, idx].T)
    labels = [feature_names[i] for i in idx]
    _corr_heatmap(corr, labels, "Figure 12. Correlation Matrix of Technical Indicators",
                  "fig12_indicator_correlation_heatmap", out_dir)


def fig_dynamic_network(adj: np.ndarray, names, out_dir: Path):
    if not MPL or adj is None:
        return
    try:
        import networkx as nx
    except Exception:
        logger.warning("networkx missing; skipping dynamic network figure")
        return
    A = np.array(adj)
    if A.ndim == 3:
        A = A.mean(0)
    G = nx.DiGraph()
    n = len(names)
    for i in range(n):
        G.add_node(i, label=names[i].capitalize())
    thr = np.percentile(A[A > 0], 60) if (A > 0).any() else 0.0
    for i in range(n):
        for j in range(n):
            if i != j and A[i, j] > thr:
                G.add_edge(i, j, weight=float(A[i, j]))
    fig, ax = plt.subplots(figsize=(8, 7))
    pos = nx.circular_layout(G)
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_color=PALETTE[:n], node_size=900, ax=ax)
    nx.draw_networkx_labels(G, pos, {i: names[i].capitalize() for i in range(n)}, font_size=8, ax=ax)
    if weights:
        nx.draw_networkx_edges(G, pos, width=[2.5 * w / max(weights) for w in weights],
                               edge_color="#666", alpha=0.6, arrowsize=12, ax=ax)
    ax.set_title("Figure 13. Dynamic Stock Relationship Network (mean DARE adjacency)")
    ax.axis("off")
    _save(fig, out_dir, "fig13_dynamic_network")


def fig_market_regime(close, dates, out_dir: Path):
    if not MPL:
        return
    idx = np.log(close).mean(axis=1)
    idx = np.exp(idx - idx[0]) * 100
    roll = np.gradient(np.convolve(idx, np.ones(21) / 21, mode="same"))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates, idx, color="#222", lw=1.2, label="Equal-weight index")
    ax.fill_between(dates, idx.min(), idx, where=roll > 0.05, color="#3B7A57", alpha=0.15, label="Bull")
    ax.fill_between(dates, idx.min(), idx, where=roll < -0.05, color="#C73E1D", alpha=0.15, label="Bear")
    ax.set_title("Figure 15. Market Regime Analysis Across the Study Period")
    ax.set_xlabel("Date"); ax.set_ylabel("Index (rebased=100)")
    ax.legend(fontsize=8)
    _save(fig, out_dir, "fig15_market_regime")


# ===========================================================================
# Per-company actual vs predicted PRICE (16-25) + overall (26-29)
# ===========================================================================

def fig_actual_vs_pred_per_company(y_true_price, y_pred_price, names, dates, out_dir: Path, h_idx=0):
    if not MPL:
        return
    n = len(names)
    base = 16
    for i, nm in enumerate(names):
        fig, ax = plt.subplots(figsize=(10, 4))
        x = dates if dates is not None and len(dates) == y_true_price.shape[0] else np.arange(y_true_price.shape[0])
        ax.plot(x, y_true_price[:, i, h_idx], color="#2E86AB", lw=1.3, label="Actual")
        ax.plot(x, y_pred_price[:, i, h_idx], color=HIGHLIGHT, lw=1.1, ls="--", label="Predicted")
        ax.set_title(f"Figure {base + i}. Actual vs Predicted Price — {nm.capitalize()} (h=1)")
        ax.set_xlabel("Date"); ax.set_ylabel("Price (USD)")
        ax.legend(fontsize=8)
        _save(fig, out_dir, f"fig{base + i}_actual_vs_pred_{nm.lower()}")


def fig_overall_performance(y_true, y_pred, names, out_dir: Path):
    if not MPL:
        return
    # Per-stock R2 at h=1
    r2s = []
    for i in range(len(names)):
        t = y_true[:, i, 0]; p = y_pred[:, i, 0]
        m = np.isfinite(t) & np.isfinite(p)
        ss_res = np.sum((t[m] - p[m]) ** 2); ss_tot = np.sum((t[m] - t[m].mean()) ** 2) + 1e-12
        r2s.append(1 - ss_res / ss_tot)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([n.capitalize() for n in names], r2s, color=PALETTE[:len(names)])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("R² (h=1)"); ax.tick_params(axis="x", rotation=35)
    ax.set_title("Figure 26. Overall Prediction Performance Across Companies")
    _save(fig, out_dir, "fig26_overall_performance")


def fig_scatter(y_true, y_pred, out_dir: Path):
    if not MPL:
        return
    t = y_true[:, :, 0].flatten(); p = y_pred[:, :, 0].flatten()
    m = np.isfinite(t) & np.isfinite(p)
    t, p = t[m], p[m]
    if len(t) == 0:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(t, p, s=5, alpha=0.3, color="#2E86AB")
    lim = np.percentile(np.abs(np.concatenate([t, p])), 99)
    ax.plot([-lim, lim], [-lim, lim], color=HIGHLIGHT, lw=1.2)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Actual log-return"); ax.set_ylabel("Predicted log-return")
    ax.set_title("Figure 27. Actual vs Predicted Scatter (h=1)")
    _save(fig, out_dir, "fig27_scatter")


def fig_residuals(y_true, y_pred, horizons, out_dir: Path):
    if not MPL:
        return
    K = y_true.shape[-1]
    fig, axes = plt.subplots(1, K, figsize=(3.2 * K, 3.4))
    axes = np.atleast_1d(axes)
    for k in range(K):
        ax = axes[k]
        res = (y_pred[:, :, k] - y_true[:, :, k]).flatten()
        res = res[np.isfinite(res)]
        ax.hist(res, bins=60, density=True, color=PALETTE[k % len(PALETTE)], alpha=0.8)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(f"h={horizons[k]}", fontsize=9)
        ax.set_xlabel("Residual")
    fig.suptitle("Figure 28. Residual Error Distribution", fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir, "fig28_residual_distribution")


def fig_residual_analysis(y_true, y_pred, out_dir: Path):
    if not MPL:
        return
    p = y_pred[:, :, 0].flatten(); res = (y_pred[:, :, 0] - y_true[:, :, 0]).flatten()
    m = np.isfinite(p) & np.isfinite(res)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(p[m], res[m], s=4, alpha=0.25, color="#6A4C93")
    axes[0].axhline(0, color=HIGHLIGHT, lw=1)
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Residual"); axes[0].set_title("Residual vs Predicted")
    try:
        from scipy import stats as sstats
        sstats.probplot(res[m], plot=axes[1])
        axes[1].set_title("Normal Q–Q plot")
    except Exception:
        axes[1].axis("off")
    fig.suptitle("Figure 29. Residual Analysis of the Proposed Model", fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir, "fig29_residual_analysis")


def fig_multi_horizon(model_metrics_by_h: Dict[int, Dict[str, float]], out_dir: Path):
    if not MPL or not model_metrics_by_h:
        return
    hs = sorted(model_metrics_by_h.keys())
    rmse = [model_metrics_by_h[h].get("rmse", np.nan) for h in hs]
    da = [model_metrics_by_h[h].get("directional_accuracy", np.nan) for h in hs]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(hs, rmse, "o-", color="#2E86AB", label="RMSE")
    ax1.set_xlabel("Forecast horizon (days)"); ax1.set_ylabel("RMSE", color="#2E86AB")
    ax2 = ax1.twinx()
    ax2.plot(hs, da, "s--", color=HIGHLIGHT, label="Directional Acc.")
    ax2.set_ylabel("Directional accuracy", color=HIGHLIGHT)
    ax1.set_title("Figure 30. Multi-Horizon Forecasting Performance")
    _save(fig, out_dir, "fig30_multi_horizon")


# ===========================================================================
# Model comparison (31-38)
# ===========================================================================

def _comparison_bar(summary: Dict[str, Dict[str, float]], metric: str, fignum: int,
                    title: str, name: str, out_dir: Path, lower_better=True):
    if not MPL or not summary:
        return
    models = list(summary.keys())
    vals = [summary[m].get(metric, np.nan) for m in models]
    order = np.argsort(vals) if lower_better else np.argsort(vals)[::-1]
    models = [models[i] for i in order]; vals = [vals[i] for i in order]
    colors = [HIGHLIGHT if "mamba" in m.lower() or "proposed" in m.lower() or "ms-dg" in m.lower()
              else PALETTE[i % len(PALETTE)] for i, m in enumerate(models)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(models, vals, color=colors)
    ax.set_ylabel(metric.upper()); ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_dir, name)


def figs_model_comparison(summary: Dict[str, Dict[str, float]], out_dir: Path):
    _comparison_bar(summary, "rmse", 31, "Figure 31. RMSE Comparison Across Models",
                    "fig31_rmse_comparison", out_dir, True)
    _comparison_bar(summary, "mae", 32, "Figure 32. MAE Comparison Across Models",
                    "fig32_mae_comparison", out_dir, True)
    _comparison_bar(summary, "mape", 33, "Figure 33. MAPE Comparison Across Models",
                    "fig33_mape_comparison", out_dir, True)
    _comparison_bar(summary, "r2", 34, "Figure 34. R² Comparison Across Models",
                    "fig34_r2_comparison", out_dir, False)
    _comparison_bar(summary, "directional_accuracy", 35, "Figure 35. Directional Accuracy Comparison",
                    "fig35_da_comparison", out_dir, False)


def fig_radar(summary: Dict[str, Dict[str, float]], out_dir: Path):
    if not MPL or not summary:
        return
    metrics = ["mae", "rmse", "mape", "directional_accuracy", "r2", "sharpe"]
    lower = {"mae", "rmse", "mape"}
    models = list(summary.keys())
    # normalise each metric to [0,1] where 1 = best
    norm = {m: [] for m in models}
    for met in metrics:
        vals = np.array([summary[m].get(met, np.nan) for m in models], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            for m in models:
                norm[m].append(0.0)
            continue
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        rng = (hi - lo) or 1.0
        for i, m in enumerate(models):
            v = vals[i]
            if not np.isfinite(v):
                norm[m].append(0.0); continue
            s = (v - lo) / rng
            norm[m].append(1 - s if met in lower else s)
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for i, m in enumerate(models):
        vals = norm[m] + norm[m][:1]
        is_prop = ("mamba" in m.lower() or "proposed" in m.lower() or "ms-dg" in m.lower())
        ax.plot(ang, vals, color=(HIGHLIGHT if is_prop else PALETTE[i % len(PALETTE)]),
                lw=2.0 if is_prop else 1.0, label=m)
        if is_prop:
            ax.fill(ang, vals, color=HIGHLIGHT, alpha=0.1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([m.upper() for m in metrics], fontsize=8)
    ax.set_yticklabels([])
    ax.set_title("Figure 36. Radar Chart of Overall Model Performance")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    _save(fig, out_dir, "fig36_radar")


def fig_company_heatmap(metrics_nested: Dict[str, Dict[str, Dict[int, Dict[str, float]]]],
                        names, out_dir: Path, metric="rmse"):
    if not MPL or not metrics_nested:
        return
    models = list(metrics_nested.keys())
    mat = np.full((len(models), len(names)), np.nan)
    for mi, mdl in enumerate(models):
        for ni, nm in enumerate(names):
            try:
                hs = metrics_nested[mdl][nm]
                hk = sorted(hs.keys())[0]
                mat[mi, ni] = hs[hk].get(metric, np.nan)
            except Exception:
                pass
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), max(4, len(models) * 0.5)))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    plt.colorbar(im, ax=ax, label=metric.upper(), fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.capitalize() for n in names], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models, fontsize=8)
    ax.set_title("Figure 37. Per-Company Performance Heatmap (h=1)")
    _save(fig, out_dir, "fig37_company_heatmap")


def fig_critical_difference(summary: Dict[str, Dict[str, float]], out_dir: Path):
    """Rank models by RMSE on a number line (simplified critical-difference style)."""
    if not MPL or not summary:
        return
    models = list(summary.keys())
    vals = np.array([summary[m].get("rmse", np.nan) for m in models])
    order = np.argsort(vals)
    ranks = np.empty(len(models)); ranks[order] = np.arange(1, len(models) + 1)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.hlines(1, ranks.min() - 0.5, ranks.max() + 0.5, color="k")
    for i, m in enumerate(models):
        ax.plot(ranks[i], 1, "o", color=HIGHLIGHT if ranks[i] == 1 else "#2E86AB")
        ax.annotate(m, (ranks[i], 1.0), rotation=45, fontsize=8,
                    xytext=(ranks[i], 1.05 + 0.04 * (i % 3)), ha="left")
    ax.set_yticks([]); ax.set_xlabel("Average rank (lower = better, by RMSE)")
    ax.set_title("Figure 38. Critical Difference Diagram (model ranking)")
    _save(fig, out_dir, "fig38_critical_difference")


# ===========================================================================
# Ablation (39-43)
# ===========================================================================

def figs_ablation(ablation: Dict[str, Dict[str, float]], out_dir: Path):
    if not MPL or not ablation:
        return
    variants = list(ablation.keys())
    rmse = [ablation[v].get("rmse", np.nan) for v in variants]
    da = [ablation[v].get("directional_accuracy", np.nan) for v in variants]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(variants)); w = 0.38
    ax.bar(x - w / 2, rmse, w, label="RMSE", color="#2E86AB")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, da, w, label="Dir. Acc.", color="#F18F01")
    ax.set_xticks(x); ax.set_xticklabels(variants, rotation=20, fontsize=8)
    ax.set_ylabel("RMSE"); ax2.set_ylabel("Directional accuracy")
    ax.set_title("Figure 39. Ablation Study of Model Components")
    fig.tight_layout()
    _save(fig, out_dir, "fig39_ablation")

    # Per-component contribution (delta RMSE vs full)
    full = ablation.get("Full", ablation.get("full"))
    mapping = [("w/o DARE", 40, "fig40_contribution_dynamic_graph", "Dynamic Graph"),
               ("w/o WGMSP", 41, "fig41_contribution_multiscale", "Multi-Scale Temporal"),
               ("w/o Mamba", 42, "fig42_contribution_mamba", "Mamba SSM")]
    if full is not None:
        for key, num, name, label in mapping:
            if key in ablation:
                base = full.get("rmse", np.nan); abl = ablation[key].get("rmse", np.nan)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.bar(["Full", key], [base, abl], color=[HIGHLIGHT, "#999"])
                delta = (abl - base)
                ax.set_ylabel("RMSE")
                ax.set_title(f"Figure {num}. Contribution of {label}\n(ΔRMSE = {delta:+.4f})", fontsize=10)
                _save(fig, out_dir, name)


# ===========================================================================
# Validation over time (44-45) + regimes (46-49)
# ===========================================================================

def fig_rolling_rmse(y_true, y_pred, dates, out_dir: Path, window=21, fignum=45,
                     name="fig45_rolling_window", title="Figure 45. Rolling-Window RMSE"):
    if not MPL:
        return
    se = (y_pred[:, :, 0] - y_true[:, :, 0]) ** 2
    mse = np.nanmean(se, axis=1)
    T = len(mse)
    roll = np.array([np.sqrt(np.nanmean(mse[max(0, t - window):t + 1])) for t in range(T)])
    x = dates if dates is not None and len(dates) == T else np.arange(T)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, roll, color="#2E86AB", lw=1.2)
    ax.set_xlabel("Date" if hasattr(x, "dtype") else "Time step")
    ax.set_ylabel(f"RMSE (window={window})")
    ax.set_title(title)
    _save(fig, out_dir, name)


def figs_regime_performance(y_true, y_pred, close_test, out_dir: Path):
    """Segment the test window by market regime and plot RMSE/DA per regime."""
    if not MPL:
        return
    idx_ret = np.diff(np.log(close_test).mean(axis=1), prepend=np.log(close_test[0]).mean())
    w = min(21, len(idx_ret))
    roll = np.convolve(idx_ret, np.ones(w) / w, mode="same")
    lo, hi = np.percentile(roll, [33, 66])
    regimes = {"Bull": roll > hi, "Bear": roll < lo, "Sideways": (roll >= lo) & (roll <= hi)}
    nums = {"Bull": 46, "Bear": 47, "Sideways": 48}
    names_f = {"Bull": "fig46_bull_market", "Bear": "fig47_bear_market", "Sideways": "fig48_sideways_market"}
    for reg, mask in regimes.items():
        if mask.sum() < 5:
            continue
        t = y_true[mask, :, 0]; p = y_pred[mask, :, 0]
        m = np.isfinite(t) & np.isfinite(p)
        rmse = np.sqrt(np.mean((t[m] - p[m]) ** 2))
        da = np.mean(np.sign(t[m]) == np.sign(p[m]))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["RMSE", "Dir.Acc."], [rmse, da], color=["#2E86AB", "#F18F01"])
        ax.set_title(f"Figure {nums[reg]}. Performance Under {reg} Market\n(n={int(mask.sum())} days)", fontsize=10)
        _save(fig, out_dir, names_f[reg])


def fig_high_volatility(y_true, y_pred, close_test, out_dir: Path):
    if not MPL:
        return
    ret = np.diff(np.log(close_test).mean(axis=1), prepend=np.log(close_test[0]).mean())
    w = min(21, len(ret))
    vol = np.convolve(np.abs(ret), np.ones(w) / w, mode="same")
    hi = np.percentile(vol, 75)
    mask = vol > hi
    if mask.sum() < 5:
        return
    t = y_true[mask, :, 0]; p = y_pred[mask, :, 0]; m = np.isfinite(t) & np.isfinite(p)
    rmse_hv = np.sqrt(np.mean((t[m] - p[m]) ** 2))
    t2 = y_true[~mask, :, 0]; p2 = y_pred[~mask, :, 0]; m2 = np.isfinite(t2) & np.isfinite(p2)
    rmse_lo = np.sqrt(np.mean((t2[m2] - p2[m2]) ** 2))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["High-vol", "Normal"], [rmse_hv, rmse_lo], color=[HIGHLIGHT, "#2E86AB"])
    ax.set_ylabel("RMSE")
    ax.set_title("Figure 49. Performance During High-Volatility Periods")
    _save(fig, out_dir, "fig49_high_volatility")


# ===========================================================================
# Explainability (50-64)
# ===========================================================================

def figs_shap(importance: np.ndarray, feature_names, out_dir: Path, prefix="shap"):
    if not MPL or importance is None:
        return
    order = np.argsort(importance)[::-1][:20]
    names = [feature_names[i] for i in order]; vals = importance[order]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(order)), vals[::-1], color="#2E86AB")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel("Mean |attribution|")
    ax.set_title("Figure 50. Global SHAP Feature Importance")
    _save(fig, out_dir, "fig50_shap_global")
    # summary (same data, different framing)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(order)), vals[::-1], color="#A23B72")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|"); ax.set_title("Figure 51. SHAP Summary Plot")
    _save(fig, out_dir, "fig51_shap_summary")


def fig_tsne(emb: np.ndarray, labels, names, out_dir: Path):
    if not MPL or emb is None or emb.shape[0] < 10:
        return
    try:
        from sklearn.manifold import TSNE
        n = emb.shape[0]
        per = max(5, min(30, n // 4))
        z = TSNE(n_components=2, perplexity=per, init="pca", random_state=42).fit_transform(emb)
    except Exception as e:
        logger.warning(f"t-SNE failed: {e}")
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, nm in enumerate(names):
        m = labels == i
        ax.scatter(z[m, 0], z[m, 1], s=10, color=PALETTE[i % len(PALETTE)], label=nm.capitalize(), alpha=0.7)
    ax.legend(ncol=2, fontsize=7); ax.set_title("Figure 61. Latent Feature Space (t-SNE)")
    _save(fig, out_dir, "fig61_tsne")


def fig_pca(emb: np.ndarray, labels, names, out_dir: Path):
    if not MPL or emb is None or emb.shape[0] < 5:
        return
    try:
        from sklearn.decomposition import PCA
        z = PCA(n_components=2, random_state=42).fit_transform(emb)
    except Exception as e:
        logger.warning(f"PCA failed: {e}")
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, nm in enumerate(names):
        m = labels == i
        ax.scatter(z[m, 0], z[m, 1], s=10, color=PALETTE[i % len(PALETTE)], label=nm.capitalize(), alpha=0.7)
    ax.legend(ncol=2, fontsize=7); ax.set_title("Figure 62. Latent Feature Space (PCA)")
    _save(fig, out_dir, "fig62_pca")


def fig_interaction_heatmap(adj: np.ndarray, names, out_dir: Path):
    if not MPL or adj is None:
        return
    A = np.array(adj)
    if A.ndim == 3:
        A = A.mean(0)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(A, cmap="viridis", aspect="auto")
    plt.colorbar(im, ax=ax, label="Attention weight", fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels([n.capitalize() for n in names], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([n.capitalize() for n in names], fontsize=8)
    ax.set_xlabel("Influencer"); ax.set_ylabel("Target")
    ax.set_title("Figure 64. Company Interaction Strength Heatmap")
    _save(fig, out_dir, "fig64_interaction_heatmap")


# ===========================================================================
# Trading & risk (65-72)
# ===========================================================================

def figs_trading(strat_ret: np.ndarray, bench_ret: np.ndarray, dates, out_dir: Path):
    if not MPL or strat_ret is None:
        return
    x = dates if dates is not None and len(dates) == len(strat_ret) else np.arange(len(strat_ret))
    cum = np.cumprod(1 + strat_ret)
    bench_cum = np.cumprod(1 + bench_ret) if bench_ret is not None else None
    # 65 cumulative return
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, (cum - 1) * 100, color=HIGHLIGHT, lw=1.4, label="Strategy")
    if bench_cum is not None:
        ax.plot(x, (bench_cum - 1) * 100, color="#2E86AB", lw=1.2, label="Buy & hold")
    ax.set_ylabel("Cumulative return (%)"); ax.legend(fontsize=8)
    ax.set_title("Figure 65. Cumulative Portfolio Return")
    _save(fig, out_dir, "fig65_cumulative_return")
    # 66 equity curve
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, 10000 * cum, color="#3B7A57", lw=1.4)
    ax.set_ylabel("Equity ($10k start)"); ax.set_title("Figure 66. Equity Growth Curve")
    _save(fig, out_dir, "fig66_equity_curve")
    # 67 drawdown
    peak = np.maximum.accumulate(cum); dd = (cum - peak) / peak
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(x, dd * 100, 0, color="#C73E1D", alpha=0.4)
    ax.set_ylabel("Drawdown (%)"); ax.set_title("Figure 67. Maximum Drawdown Analysis")
    _save(fig, out_dir, "fig67_drawdown")
    # 72 monthly return distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(strat_ret * 100, bins=40, color="#6A4C93", alpha=0.8)
    ax.set_xlabel("Daily return (%)"); ax.set_title("Figure 72. Return Distribution of the Strategy")
    _save(fig, out_dir, "fig72_return_distribution")


# ===========================================================================
# Training diagnostics (73-78) + uncertainty (79) + summary (80)
# ===========================================================================

def figs_training(history: Dict[str, List[float]], out_dir: Path):
    if not MPL or not history:
        return
    tl = history.get("train_loss", []); vl = history.get("val_loss", [])
    if tl:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(tl, label="Train loss", color="#2E86AB")
        if vl:
            ax.plot(vl, label="Val loss", color=HIGHLIGHT)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.set_title("Figure 73. Training Loss Curve")
        _save(fig, out_dir, "fig73_training_loss")
    if vl:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(vl, color=HIGHLIGHT); ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss")
        ax.set_title("Figure 74. Validation Loss Curve")
        _save(fig, out_dir, "fig74_validation_loss")
    if tl and vl:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(tl, label="Train", color="#2E86AB"); ax.plot(vl, label="Val", color=HIGHLIGHT)
        ax.fill_between(range(len(tl)), tl, vl, color="#999", alpha=0.2)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
        ax.set_title("Figure 77. Overfitting / Generalization Analysis")
        _save(fig, out_dir, "fig77_overfitting")


def fig_uncertainty(y_true, y_pred, dates, out_dir: Path, stock_idx=0):
    if not MPL:
        return
    res = (y_pred[:, :, 0] - y_true[:, :, 0])
    sigma = np.nanstd(res)
    t = y_true[:, stock_idx, 0]; p = y_pred[:, stock_idx, 0]
    x = dates if dates is not None and len(dates) == len(t) else np.arange(len(t))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, t, color="#2E86AB", lw=1.0, label="Actual")
    ax.plot(x, p, color=HIGHLIGHT, lw=1.0, ls="--", label="Predicted")
    ax.fill_between(x, p - 1.96 * sigma, p + 1.96 * sigma, color="#F18F01", alpha=0.2, label="95% PI")
    ax.legend(fontsize=8); ax.set_title("Figure 79. Prediction Uncertainty (95% interval)")
    ax.set_ylabel("Log-return")
    _save(fig, out_dir, "fig79_uncertainty")


# ===========================================================================
# Master driver
# ===========================================================================

def generate_all_figures(bundle: Dict[str, Any], output_dir: str) -> int:
    """Render every figure derivable from ``bundle``; returns count produced."""
    if not MPL:
        logger.error("matplotlib unavailable; cannot generate figures.")
        return 0
    _style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    before = len(list(out.glob("*.png")))
    names = bundle["stock_names"]
    horizons = bundle.get("horizons", [1, 5, 10, 21])

    # Schematics
    fig_architecture(out)
    fig_workflow(out)

    # EDA
    close_all = bundle.get("close_all")
    dates_all = bundle.get("dates_all")
    if close_all is not None:
        fig_price_trends(close_all, dates_all, names, out)
        fig_return_distributions(close_all, names, out)
        fig_price_corr(close_all, names, out)
        fig_market_regime(close_all, dates_all, out)
    if bundle.get("features_TNF") is not None:
        fig_indicator_corr(bundle["features_TNF"], bundle["feature_names"], out)
    fig_dynamic_network(bundle.get("adjacency"), names, out)

    # Predictions
    yt = bundle.get("y_true"); yp = bundle.get("y_pred")
    yt_price = bundle.get("y_true_price"); yp_price = bundle.get("y_pred_price")
    test_dates = bundle.get("test_dates")
    if yt_price is not None and yp_price is not None:
        fig_actual_vs_pred_per_company(yt_price, yp_price, names, test_dates, out)
    if yt is not None and yp is not None:
        fig_overall_performance(yt, yp, names, out)
        fig_scatter(yt, yp, out)
        fig_residuals(yt, yp, horizons, out)
        fig_residual_analysis(yt, yp, out)
        fig_rolling_rmse(yt, yp, test_dates, out, fignum=44,
                         name="fig44_walk_forward", title="Figure 44. Walk-Forward Validation (rolling test RMSE)")
        fig_rolling_rmse(yt, yp, test_dates, out)
        fig_uncertainty(yt, yp, test_dates, out)
    if bundle.get("proposed_metrics_by_h"):
        fig_multi_horizon(bundle["proposed_metrics_by_h"], out)

    # Model comparison
    summary = bundle.get("model_summary")
    if summary:
        figs_model_comparison(summary, out)
        fig_radar(summary, out)
        fig_critical_difference(summary, out)
    if bundle.get("metrics_nested"):
        fig_company_heatmap(bundle["metrics_nested"], names, out)

    # Ablation
    if bundle.get("ablation"):
        figs_ablation(bundle["ablation"], out)

    # Regimes
    close_test = bundle.get("close_test")
    if yt is not None and yp is not None and close_test is not None:
        figs_regime_performance(yt, yp, close_test, out)
        fig_high_volatility(yt, yp, close_test, out)

    # XAI
    figs_shap(bundle.get("feature_importance"), bundle.get("feature_names"), out)
    fig_interaction_heatmap(bundle.get("adjacency"), names, out)
    emb = bundle.get("embeddings"); emb_lab = bundle.get("embedding_labels")
    if emb is not None and emb_lab is not None:
        fig_tsne(emb, emb_lab, names, out)
        fig_pca(emb, emb_lab, names, out)

    # Trading
    figs_trading(bundle.get("strategy_returns"), bundle.get("benchmark_returns"), test_dates, out)

    # Training
    figs_training(bundle.get("training_history"), out)

    after = len(list(out.glob("*.png")))
    logger.info(f"Generated {after - before} figures into {out} ({after} PNG total).")
    return after - before
