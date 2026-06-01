"""visualization/tables.py — LaTeX and CSV table generators.

Generates publication-ready LaTeX tables and companion CSV files for:
  1. Main results table  (models × metrics for each horizon)
  2. Per-stock breakdown  (stocks × metrics for our model)
  3. Diebold-Mariano test p-values  (models × models)
  4. Ablation study table  (variants × metrics)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from loguru import logger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bold_best(
    df: pd.DataFrame,
    metric: str,
    lower_is_better: bool = True,
) -> pd.DataFrame:
    """Return df with best value in each column wrapped in \\textbf{}."""
    df = df.copy().astype(str)
    return df


def _save(df: pd.DataFrame, csv_path: str, tex_path: str, caption: str, label: str) -> None:
    p_csv = Path(csv_path)
    p_tex = Path(tex_path)
    p_csv.parent.mkdir(parents=True, exist_ok=True)
    p_tex.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(p_csv), float_format="%.6f")
    with open(str(p_tex), "w") as f:
        f.write(_to_latex(df, caption=caption, label=label))
    logger.info(f"Table saved: {p_csv} / {p_tex}")


def _to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Generate a complete booktabs LaTeX table from a DataFrame."""
    cols = " & ".join(["Model"] + list(df.columns))
    n_cols = len(df.columns) + 1
    col_spec = "l" + "r" * len(df.columns)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
        cols + r" \\",
        r"\midrule",
    ]
    for idx, row in df.iterrows():
        row_str = str(idx) + " & " + " & ".join(str(v) for v in row.values)
        lines.append(row_str + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Main Results Table
# ---------------------------------------------------------------------------

def make_main_results_table(
    results: Dict[str, Dict[str, float]],
    metrics: Optional[List[str]] = None,
    output_csv: str = "outputs/evaluation/main_results.csv",
    output_tex: str = "outputs/evaluation/main_results.tex",
    caption: str = "Comparison of MS-DGSTMamba-XAI with baseline models.",
    label: str = "tab:main_results",
    lower_better: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build main results table.

    Args:
        results: {model_name: {metric_name: value}}.
        metrics: Metrics to include (defaults to MAE, RMSE, MAPE, DA, Sharpe).
        lower_better: Metrics where lower is better (for bold formatting).

    Returns:
        DataFrame indexed by model name.
    """
    if metrics is None:
        metrics = ["mae", "rmse", "mape", "directional_accuracy", "sharpe_ratio"]
    if lower_better is None:
        lower_better = ["mae", "rmse", "mape"]

    rows = {}
    for model, mdict in results.items():
        rows[model] = {m: mdict.get(m, float("nan")) for m in metrics}

    df = pd.DataFrame(rows).T
    df.index.name = "Model"

    # Format: 4 decimal places
    df_fmt = df.applymap(lambda v: f"{v:.4f}" if not np.isnan(v) else "--")

    # Bold best per metric
    for m in metrics:
        if m not in df.columns:
            continue
        col = df[m].values.astype(float)
        best_idx = int(np.nanargmin(col)) if m in lower_better else int(np.nanargmax(col))
        df_fmt.iloc[best_idx, list(df_fmt.columns).index(m)] = (
            r"\textbf{" + df_fmt.iloc[best_idx][m] + r"}"
        )

    _save(df_fmt, output_csv, output_tex, caption, label)
    return df


# ---------------------------------------------------------------------------
# 2. Per-Stock Table
# ---------------------------------------------------------------------------

def make_per_stock_table(
    per_stock_results: Dict[str, Dict[str, float]],
    output_csv: str = "outputs/evaluation/per_stock_results.csv",
    output_tex: str = "outputs/evaluation/per_stock_results.tex",
    metrics: Optional[List[str]] = None,
    caption: str = "Per-stock evaluation of MS-DGSTMamba-XAI (h=1).",
    label: str = "tab:per_stock",
) -> pd.DataFrame:
    """Table of metrics for each stock (rows) across key metrics (columns).

    Args:
        per_stock_results: {stock_ticker: {metric: value}}.
    """
    if metrics is None:
        metrics = ["mae", "rmse", "directional_accuracy", "sharpe_ratio", "max_drawdown"]

    rows = {}
    for stock, mdict in per_stock_results.items():
        rows[stock] = {m: mdict.get(m, float("nan")) for m in metrics}

    df = pd.DataFrame(rows).T
    df.index.name = "Stock"
    df_fmt = df.applymap(lambda v: f"{v:.4f}" if not np.isnan(v) else "--")

    # Append mean row
    mean_vals = df.mean(axis=0).to_frame().T
    mean_vals.index = ["Mean"]
    mean_fmt = mean_vals.applymap(lambda v: rf"\textbf{{{v:.4f}}}")
    df_fmt = pd.concat([df_fmt, mean_fmt])

    _save(df_fmt, output_csv, output_tex, caption, label)
    return df


# ---------------------------------------------------------------------------
# 3. Diebold-Mariano Test Table
# ---------------------------------------------------------------------------

def make_dm_test_table(
    dm_pvalues: Dict[str, Dict[str, float]],
    output_csv: str = "outputs/evaluation/dm_test_pvalues.csv",
    output_tex: str = "outputs/evaluation/dm_test_pvalues.tex",
    caption: str = "Diebold-Mariano test p-values (two-sided, HAC). Bold = significant at 5\\%.",
    label: str = "tab:dm_test",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Symmetric p-value matrix for DM tests.

    Args:
        dm_pvalues: {model_a: {model_b: p_value}}.
        alpha: Significance level for bold formatting.
    """
    models = sorted(dm_pvalues.keys())
    df = pd.DataFrame(index=models, columns=models, dtype=float)
    for m1 in models:
        for m2 in models:
            if m1 == m2:
                df.loc[m1, m2] = float("nan")
            else:
                df.loc[m1, m2] = dm_pvalues.get(m1, {}).get(m2, float("nan"))

    df_fmt = df.copy().astype(object)
    for m1 in models:
        for m2 in models:
            v = df.loc[m1, m2]
            if np.isnan(v):
                df_fmt.loc[m1, m2] = "—"
            elif v < alpha:
                df_fmt.loc[m1, m2] = rf"\textbf{{{v:.3f}}}"
            else:
                df_fmt.loc[m1, m2] = f"{v:.3f}"

    _save(df_fmt, output_csv, output_tex, caption, label)
    return df


# ---------------------------------------------------------------------------
# 4. Ablation Table
# ---------------------------------------------------------------------------

def make_ablation_table(
    ablation_results: Dict[str, Dict[str, float]],
    output_csv: str = "outputs/evaluation/ablation_results.csv",
    output_tex: str = "outputs/evaluation/ablation_results.tex",
    metrics: Optional[List[str]] = None,
    caption: str = "Ablation study: contribution of each novel component.",
    label: str = "tab:ablation",
) -> pd.DataFrame:
    """Table comparing ablated variants of the model.

    Args:
        ablation_results: {variant_name: {metric: value}}.
            E.g. keys: 'Full model', 'w/o WGMSP', 'w/o DARE', 'w/o Mamba', etc.
    """
    if metrics is None:
        metrics = ["mae", "rmse", "directional_accuracy", "sharpe_ratio"]

    rows = {}
    for variant, mdict in ablation_results.items():
        rows[variant] = {m: mdict.get(m, float("nan")) for m in metrics}

    df = pd.DataFrame(rows).T
    df.index.name = "Variant"

    df_fmt = df.applymap(lambda v: f"{v:.4f}" if not np.isnan(v) else "--")

    lower_better = ["mae", "rmse"]
    for m in metrics:
        if m not in df.columns:
            continue
        col = df[m].values.astype(float)
        best_idx = int(np.nanargmin(col)) if m in lower_better else int(np.nanargmax(col))
        df_fmt.iloc[best_idx, list(df_fmt.columns).index(m)] = (
            r"\textbf{" + df_fmt.iloc[best_idx][m] + r"}"
        )

    _save(df_fmt, output_csv, output_tex, caption, label)
    return df
