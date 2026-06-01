"""evaluation/evaluate.py — Full evaluation pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from evaluation.metrics import evaluate_all_metrics
from evaluation.statistical_tests import run_all_statistical_tests


def run_full_evaluation(
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    model_names: List[str],
    horizons: List[int] = [1, 5, 10, 21],
    stock_names: Optional[List[str]] = None,
    output_dir: str = "results",
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> Dict:
    """Run full evaluation: metrics + statistical tests + save tables.

    Args:
        predictions: Dict model_name → (T, N, K) predictions.
        targets: (T, N, K) ground truth.
        model_names: Ordered list of model names.
        horizons: Prediction horizons.
        stock_names: Stock ticker names.
        output_dir: Base results directory.
        alpha: Significance level.
        bonferroni: Apply Bonferroni correction.

    Returns:
        Results dict.
    """
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    T, N, K = targets.shape
    if stock_names is None:
        stock_names = [f"stock_{i}" for i in range(N)]

    all_results = {}

    # Per-model, per-stock, per-horizon metrics
    for mname in model_names:
        if mname not in predictions:
            logger.warning(f"No predictions for model '{mname}'; skipping.")
            continue
        pred = predictions[mname]
        model_metrics = evaluate_all_metrics(pred, targets, horizons, stock_names)
        all_results[mname] = model_metrics

    # Flatten to DataFrame
    rows = []
    for mname, model_res in all_results.items():
        for stock, stock_res in model_res.items():
            for h, metrics in stock_res.items():
                row = {"model": mname, "stock": stock, "horizon": h}
                row.update(metrics)
                rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(tables_dir / "main_results.csv", index=False)
        _save_latex_table(df, tables_dir / "main_results.tex",
                          caption="Main Results: All Models, Stocks, and Horizons",
                          label="tab:main_results")
        logger.info(f"Saved main_results.csv to {tables_dir}")

    # Per-stock summary
    if rows:
        per_stock = df.groupby(["model", "stock"]).agg({
            "mae": "mean", "rmse": "mean", "directional_accuracy": "mean", "sharpe": "mean"
        }).reset_index()
        per_stock.to_csv(tables_dir / "per_stock_results.csv", index=False)

    # Statistical tests
    stat_results = run_all_statistical_tests(
        predictions, targets, model_names, horizons, stock_names, alpha, bonferroni
    )

    # Save DM p-value tables
    for h_key, h_res in stat_results.items():
        if "dm_pvalues" in h_res:
            dm_df = h_res["dm_pvalues"]
            h_val = h_key.replace("horizon_", "")
            dm_df.to_csv(tables_dir / f"dm_test_pvalues_h{h_val}.csv")

    # Aggregate DM table (h=1)
    if "horizon_1" in stat_results and "dm_pvalues" in stat_results["horizon_1"]:
        dm_h1 = stat_results["horizon_1"]["dm_pvalues"]
        dm_h1.to_csv(tables_dir / "dm_test_pvalues.csv")
        _save_latex_table(dm_h1.reset_index(), tables_dir / "dm_test_pvalues.tex",
                          caption="Diebold-Mariano Test p-values (h=1)",
                          label="tab:dm_test")

    # Save full results JSON
    with open(tables_dir / "full_results.json", "w") as f:
        # Convert numpy values to native Python
        json.dump(_numpy_to_python(all_results), f, indent=2)

    logger.info("Full evaluation complete.")
    return {"metrics": all_results, "statistical_tests": stat_results}


def _numpy_to_python(obj):
    """Recursively convert numpy types to Python native for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_numpy_to_python(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _save_latex_table(
    df: pd.DataFrame,
    path: Path,
    caption: str = "",
    label: str = "",
    float_fmt: str = "%.4f",
) -> None:
    """Save DataFrame as LaTeX table."""
    try:
        latex = df.to_latex(
            index=False,
            float_format=float_fmt,
            caption=caption,
            label=label,
            longtable=False,
        )
        with open(path, "w") as f:
            f.write(latex)
    except Exception as e:
        logger.warning(f"LaTeX table save failed for {path}: {e}")


def save_ablation_results(
    ablation_results: Dict[str, Dict],
    output_dir: str = "results",
) -> None:
    """Save ablation study results to CSV and LaTeX."""
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for variant, metrics in ablation_results.items():
        row = {"variant": variant}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "ablation_results.csv", index=False)
    _save_latex_table(df, tables_dir / "ablation_results.tex",
                      caption="Ablation Study Results",
                      label="tab:ablation")
    logger.info(f"Ablation results saved to {tables_dir}")
