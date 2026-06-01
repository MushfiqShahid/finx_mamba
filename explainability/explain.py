"""explainability/explain.py — Orchestrator for all XAI analyses.

Runs SHAP, Integrated Gradients, and Attention Visualisation and saves
all results to the specified output directory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from loguru import logger

from explainability.shap_analysis import SHAPExplainer
from explainability.integrated_gradients import IGExplainer
from explainability.attention_viz import AttentionVisualizer


def run_all_explanations(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    feature_names: List[str],
    stock_names: List[str],
    device: torch.device,
    output_dir: str = "outputs/explanations",
    horizons: Optional[List[int]] = None,
    n_shap_background: int = 100,
    n_shap_test: int = 200,
    n_ig_samples: int = 200,
    ig_n_steps: int = 50,
    attention_n_batches: int = 10,
    attention_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Run all XAI methods and save outputs.

    Args:
        model: Trained MSDGSTMambaXAI.
        test_loader: DataLoader for test set.
        feature_names: 67 feature column names.
        stock_names: N stock ticker symbols.
        device: torch device.
        output_dir: Root directory for saving all XAI outputs.
        horizons: List of prediction horizons [1, 5, 10, 21].
        n_shap_background: Background samples for SHAP.
        n_shap_test: Test samples for SHAP.
        n_ig_samples: Samples for IG.
        ig_n_steps: IG interpolation steps.
        attention_n_batches: Batches for extracting attention maps.
        attention_threshold: Edge threshold for attention graph.

    Returns:
        dict with keys 'shap', 'ig', 'attention' containing results.
    """
    if horizons is None:
        horizons = [1, 5, 10, 21]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # 1. SHAP
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("Running SHAP analysis...")
    shap_exp = SHAPExplainer(
        model=model,
        feature_names=feature_names,
        device=device,
        n_background=n_shap_background,
        n_test=n_shap_test,
        horizon_idx=0,
    )
    shap_results = shap_exp.compute(
        background_loader=test_loader,
        test_loader=test_loader,
    )
    shap_exp.save(str(out_root / "shap"))
    results["shap"] = shap_results

    top_shap = shap_exp.top_features(k=20)
    logger.info("Top-20 features by SHAP:")
    for name, val in top_shap:
        logger.info(f"  {name:40s} {val:.6f}")

    # ------------------------------------------------------------------ #
    # 2. Integrated Gradients
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("Running Integrated Gradients analysis...")
    ig_exp = IGExplainer(
        model=model,
        feature_names=feature_names,
        device=device,
        n_steps=ig_n_steps,
        horizon_idx=0,
    )
    ig_results = ig_exp.compute(data_loader=test_loader, n_samples=n_ig_samples)
    ig_exp.save(str(out_root / "integrated_gradients"))
    results["ig"] = ig_results

    top_ig = ig_exp.top_features(k=20)
    logger.info("Top-20 features by IG:")
    for name, val in top_ig:
        logger.info(f"  {name:40s} {val:.6f}")

    # ------------------------------------------------------------------ #
    # 3. Attention Visualisation
    # ------------------------------------------------------------------ #
    logger.info("=" * 60)
    logger.info("Running attention extraction and visualisation...")
    attn_viz = AttentionVisualizer(
        model=model, stock_names=stock_names, device=device
    )
    attn_maps = attn_viz.extract(test_loader, n_batches=attention_n_batches)
    attn_viz.save(str(out_root / "attention"))

    attn_viz.plot_heatmap(
        str(out_root / "attention" / "attention_heatmap.png"),
        title="DARE Attention (Mean over Heads & Batches)",
    )
    attn_viz.plot_per_head_heatmap(
        str(out_root / "attention" / "attention_per_head.png")
    )
    attn_viz.plot_graph(
        str(out_root / "attention" / "attention_graph.png"),
        threshold=attention_threshold,
    )
    rollout = attn_viz.compute_attention_rollout()
    import numpy as np
    np.save(out_root / "attention" / "attention_rollout.npy", rollout)

    results["attention"] = {
        "mean_attention": attn_maps["mean_attention"],
        "per_head": attn_maps["per_head"],
        "rollout": rollout,
    }

    # ------------------------------------------------------------------ #
    # 4. Feature agreement table  (SHAP vs IG overlap)
    # ------------------------------------------------------------------ #
    _log_agreement(top_shap, top_ig, k=10)

    logger.info("=" * 60)
    logger.info(f"All XAI results saved to {out_root}")
    return results


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _log_agreement(
    top_shap: list, top_ig: list, k: int = 10
) -> None:
    """Log overlap between top-k SHAP and IG features."""
    shap_names = {n for n, _ in top_shap[:k]}
    ig_names = {n for n, _ in top_ig[:k]}
    overlap = shap_names & ig_names
    logger.info(
        f"Top-{k} feature agreement SHAP ∩ IG: {len(overlap)}/{k} "
        f"({100 * len(overlap) / k:.0f}%): {sorted(overlap)}"
    )
