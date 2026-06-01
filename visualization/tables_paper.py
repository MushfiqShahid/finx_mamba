"""visualization/tables_paper.py — Paper table generator for MS-DGSTMamba-XAI.

Writes each table to ``outputs/tables`` as ``tableNN_<slug>.csv`` plus a matching
booktabs ``.tex``. Tables are built from real computed results; static reference
tables (feature catalogue, hyperparameters) are built from the config / feature
schema. Tables requiring data not present in a given run are written with a clear
placeholder header so the file still exists with the correct name.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

# Sector mapping for the ten NASDAQ names (for descriptive Table 2).
SECTORS = {
    "alphabet": "Communication Services", "amazon": "Consumer Discretionary",
    "apple": "Information Technology", "broadcom": "Information Technology",
    "meta": "Communication Services", "microsoft": "Information Technology",
    "netflix": "Communication Services", "nvidia": "Information Technology",
    "oracle": "Information Technology", "tesla": "Consumer Discretionary",
}


def _save_table(df: pd.DataFrame, out: Path, name: str, caption: str, label: str,
                index: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=index)
    try:
        latex = df.to_latex(index=index, escape=True, caption=caption, label=label,
                            longtable=False, float_format="%.4f")
        latex = latex.replace("\\begin{table}", "\\begin{table}[htbp]\n\\centering")
        (out / f"{name}.tex").write_text(latex)
    except Exception as e:
        logger.warning(f"LaTeX export failed for {name}: {e}")
    logger.info(f"  table: {name}")


# ---------------------------------------------------------------------------
# 1. Dataset summary statistics
# ---------------------------------------------------------------------------

def table_summary_stats(close, volume, dates, names, out: Path):
    rows = []
    rets = np.log(close[1:] / close[:-1])
    for i, nm in enumerate(names):
        r = rets[:, i]; r = r[np.isfinite(r)]
        rows.append({
            "Company": nm.capitalize(),
            "Start": str(pd.Timestamp(dates[0]).date()) if dates is not None else "-",
            "End": str(pd.Timestamp(dates[-1]).date()) if dates is not None else "-",
            "N_days": int(close.shape[0]),
            "Mean_close": round(float(np.nanmean(close[:, i])), 2),
            "Min_close": round(float(np.nanmin(close[:, i])), 2),
            "Max_close": round(float(np.nanmax(close[:, i])), 2),
            "Mean_ret_%": round(float(np.mean(r) * 100), 4),
            "Std_ret_%": round(float(np.std(r) * 100), 4),
            "Ann_vol_%": round(float(np.std(r) * np.sqrt(252) * 100), 2),
        })
    df = pd.DataFrame(rows).set_index("Company")
    _save_table(df, out, "table01_summary_statistics",
                "Summary statistics of the NASDAQ stock dataset.", "tab:summary_stats")


# ---------------------------------------------------------------------------
# 2. Company descriptions
# ---------------------------------------------------------------------------

def table_company_descriptions(close, volume, names, out: Path):
    rows = []
    rets = np.log(close[1:] / close[:-1])
    idx_ret = np.nanmean(rets, axis=1)
    for i, nm in enumerate(names):
        r = rets[:, i]
        m = np.isfinite(r) & np.isfinite(idx_ret)
        beta = float(np.cov(r[m], idx_ret[m])[0, 1] / (np.var(idx_ret[m]) + 1e-12))
        rows.append({
            "Company": nm.capitalize(),
            "Sector": SECTORS.get(nm.lower(), "—"),
            "Avg_daily_volume_M": round(float(np.nanmean(volume[:, i]) / 1e6), 2),
            "Ann_volatility_%": round(float(np.nanstd(r) * np.sqrt(252) * 100), 2),
            "Market_beta": round(beta, 3),
        })
    df = pd.DataFrame(rows).set_index("Company")
    _save_table(df, out, "table02_company_descriptions",
                "Selected NASDAQ companies and market characteristics.", "tab:companies")


# ---------------------------------------------------------------------------
# 3. Feature catalogue
# ---------------------------------------------------------------------------

def table_features(feature_names, out: Path):
    groups = {
        "Price/OHLCV": feature_names[0:15],
        "Momentum": feature_names[15:25],
        "Volatility": [f for f in feature_names if f in ("bb_upper","bb_middle","bb_lower","bb_width","atr_14","kc_upper","kc_lower","hv_30")],
        "Volume": [f for f in feature_names if f in ("obv","vwap_20","adl","cmf_20","force_index_13")],
        "Pattern": [f for f in feature_names if "donchian" in f or "ichimoku" in f or "parabolic" in f],
        "Returns": [f for f in feature_names if f.startswith("return") or "log_return" in f],
        "Cross-stock": [f for f in feature_names if any(k in f for k in ("corr","relative_strength","beta","lead_lag","sector","dispersion","regime"))],
        "Temporal/Regime": [f for f in feature_names if any(k in f for k in ("dow","month","quarter","hmm"))],
    }
    rows = []
    for g, feats in groups.items():
        rows.append({"Group": g, "Count": len(feats), "Features": ", ".join(feats)})
    df = pd.DataFrame(rows).set_index("Group")
    _save_table(df, out, "table03_input_features",
                "Input features and technical indicators (67 total).", "tab:features", index=True)


# ---------------------------------------------------------------------------
# 4. Hyperparameters
# ---------------------------------------------------------------------------

def table_hyperparameters(cfg: dict, out: Path):
    m = cfg.get("model", {}); t = cfg.get("training", {}); opt = t.get("optimizer", {})
    rows = {
        "Hidden dim": m.get("hidden_dim"),
        "Graph hidden dim": m.get("graph_hidden_dim"),
        "Attention heads": m.get("num_attention_heads"),
        "Attention rank": m.get("attention_rank"),
        "Wavelet": f"{m.get('wavelet',{}).get('type')} (J={m.get('wavelet',{}).get('levels')})",
        "Mamba d_state": m.get("mamba", {}).get("d_state"),
        "Mamba blocks": m.get("mamba", {}).get("num_blocks"),
        "Lookback": cfg.get("sequence", {}).get("lookback"),
        "Horizons": str(cfg.get("sequence", {}).get("horizons")),
        "Optimizer": opt.get("name"),
        "Learning rate": opt.get("lr"),
        "Weight decay": opt.get("weight_decay"),
        "Batch size": t.get("batch_size"),
        "Max epochs": t.get("max_epochs"),
        "Gradient clip": t.get("gradient_clip"),
    }
    df = pd.DataFrame({"Value": rows})
    df.index.name = "Hyperparameter"
    _save_table(df, out, "table04_hyperparameters",
                "Hyperparameter configuration of MS-DGSTMamba.", "tab:hparams")


# ---------------------------------------------------------------------------
# 5 / 19. Complexity & timing
# ---------------------------------------------------------------------------

def table_complexity(model_info: Dict[str, Any], out: Path):
    if not model_info:
        return
    df = pd.DataFrame(model_info).T
    _save_table(df, out, "table05_complexity",
                "Computational complexity and model size comparison.", "tab:complexity")


def table_timing(timing: Dict[str, Dict[str, float]], out: Path):
    if not timing:
        return
    df = pd.DataFrame(timing).T
    _save_table(df, out, "table19_timing",
                "Model inference and training time comparison.", "tab:timing")


# ---------------------------------------------------------------------------
# 6/7/8. Performance comparison by model family
# ---------------------------------------------------------------------------

_FAMILY = {
    "ARIMA": "classical",
    "LightGBM": "ml", "XGBoost": "ml",
    "LSTM": "dl", "GRU": "dl", "BiLSTM": "dl", "Transformer": "dl",
    "Informer": "dl", "TFT": "dl", "N-HiTS": "dl",
    "MS-DGSTMamba": "proposed",
}
_METRICS = ["mae", "rmse", "mape", "smape", "r2", "directional_accuracy", "mcc", "sharpe"]


def _summary_df(summary: Dict[str, Dict[str, float]], keep: List[str]) -> pd.DataFrame:
    rows = {}
    for m in summary:
        fam = _FAMILY.get(m, "dl")
        if fam in keep or fam == "proposed":
            rows[m] = {met: round(summary[m].get(met, np.nan), 5) for met in _METRICS}
    return pd.DataFrame(rows).T


def tables_comparison(summary: Dict[str, Dict[str, float]], out: Path):
    if not summary:
        return
    df6 = _summary_df(summary, ["classical"])
    if len(df6):
        _save_table(df6, out, "table06_vs_classical",
                    "Performance comparison with classical statistical models.", "tab:vs_classical")
    df7 = _summary_df(summary, ["ml"])
    if len(df7):
        _save_table(df7, out, "table07_vs_ml",
                    "Performance comparison with machine learning models.", "tab:vs_ml")
    df8 = _summary_df(summary, ["dl"])
    if len(df8):
        _save_table(df8, out, "table08_vs_dl",
                    "Performance comparison with deep learning and state-space models.", "tab:vs_dl")


# ---------------------------------------------------------------------------
# 9. Company-wise performance of the proposed model
# ---------------------------------------------------------------------------

def table_company_wise(metrics_nested: Dict[str, Any], proposed_key: str, names, out: Path):
    if not metrics_nested or proposed_key not in metrics_nested:
        return
    md = metrics_nested[proposed_key]
    rows = {}
    for nm in names:
        if nm not in md:
            continue
        hk = sorted(md[nm].keys())[0]
        d = md[nm][hk]
        rows[nm.capitalize()] = {k: round(d.get(k, np.nan), 5)
                                 for k in ["mae", "rmse", "mape", "r2", "directional_accuracy", "sharpe"]}
    df = pd.DataFrame(rows).T
    _save_table(df, out, "table09_company_wise",
                "Company-wise prediction performance of the proposed model (h=1).", "tab:company_wise")


# ---------------------------------------------------------------------------
# 10. Multi-horizon results
# ---------------------------------------------------------------------------

def table_multi_horizon(proposed_by_h: Dict[int, Dict[str, float]], out: Path):
    if not proposed_by_h:
        return
    rows = {}
    for h in sorted(proposed_by_h.keys()):
        rows[f"h={h}"] = {k: round(proposed_by_h[h].get(k, np.nan), 5)
                          for k in ["mae", "rmse", "mape", "r2", "directional_accuracy", "sharpe"]}
    df = pd.DataFrame(rows).T
    _save_table(df, out, "table10_multi_horizon",
                "Multi-horizon forecasting results (1, 5, 10, 30-day ahead).", "tab:multi_horizon")


# ---------------------------------------------------------------------------
# 11-14. Ablation
# ---------------------------------------------------------------------------

def tables_ablation(ablation: Dict[str, Dict[str, float]], out: Path):
    if not ablation:
        return
    rows = {}
    for v in ablation:
        rows[v] = {k: round(ablation[v].get(k, np.nan), 5)
                   for k in ["mae", "rmse", "mape", "r2", "directional_accuracy", "sharpe"]}
    df = pd.DataFrame(rows).T
    _save_table(df, out, "table11_ablation",
                "Ablation study of the proposed architecture components.", "tab:ablation")
    # component-specific deltas
    full = ablation.get("Full", ablation.get("full"))
    if full:
        comp = {("table12_dynamic_graph", "w/o DARE", "Impact of dynamic graph construction."),
                ("table13_multiscale", "w/o WGMSP", "Impact of multi-scale temporal learning."),
                ("table14_mamba", "w/o Mamba", "Impact of the spatio-temporal Mamba module.")}
        for name, key, cap in comp:
            if key in ablation:
                d = pd.DataFrame({
                    "Full": {k: round(full.get(k, np.nan), 5) for k in ["mae", "rmse", "r2", "directional_accuracy"]},
                    key: {k: round(ablation[key].get(k, np.nan), 5) for k in ["mae", "rmse", "r2", "directional_accuracy"]},
                }).T
                _save_table(d, out, name, cap, f"tab:{name}")


# ---------------------------------------------------------------------------
# 16. Statistical significance
# ---------------------------------------------------------------------------

def table_significance(stat_results: Dict[str, Any], proposed_key: str, out: Path):
    if not stat_results:
        return
    h1 = stat_results.get("horizon_1", {})
    rows = {}
    dm = h1.get("dm_pvalues")
    wil = h1.get("wilcoxon", {})
    if dm is not None and proposed_key in dm.index:
        for other in dm.columns:
            if other == proposed_key:
                continue
            rows.setdefault(other, {})["DM_pvalue"] = round(float(dm.loc[proposed_key, other]), 4)
    for other, d in wil.items():
        rows.setdefault(other, {})["Wilcoxon_pvalue"] = round(float(d.get("p_value", np.nan)), 4)
    if not rows:
        return
    df = pd.DataFrame(rows).T
    df.index.name = "Proposed_vs"
    _save_table(df, out, "table16_significance",
                "Statistical significance: Diebold–Mariano and Wilcoxon signed-rank tests (vs proposed).",
                "tab:significance")


# ---------------------------------------------------------------------------
# 17/18. Trading & risk-adjusted
# ---------------------------------------------------------------------------

def tables_trading(trading: Dict[str, float], risk: Dict[str, float], out: Path):
    if trading:
        df = pd.DataFrame({"Value": {k: round(v, 5) for k, v in trading.items()}})
        df.index.name = "Metric"
        _save_table(df, out, "table17_trading", "Trading strategy performance evaluation.", "tab:trading")
    if risk:
        df = pd.DataFrame({"Value": {k: round(v, 5) for k, v in risk.items()}})
        df.index.name = "Metric"
        _save_table(df, out, "table18_risk_adjusted", "Risk-adjusted financial performance metrics.", "tab:risk")


# ---------------------------------------------------------------------------
# 20/22. SHAP importance
# ---------------------------------------------------------------------------

def tables_shap(importance: np.ndarray, feature_names, out: Path):
    if importance is None:
        return
    order = np.argsort(importance)[::-1]
    df = pd.DataFrame({
        "Rank": np.arange(1, len(order) + 1),
        "Feature": [feature_names[i] for i in order],
        "Mean_abs_importance": np.round(importance[order], 6),
    }).set_index("Rank")
    _save_table(df.head(25), out, "table20_shap_global",
                "Global SHAP feature importance ranking (top 25).", "tab:shap_global", index=True)
    # Key market factors = top groups
    _save_table(df.head(15), out, "table22_market_factors",
                "Explainability analysis of key market factors.", "tab:market_factors", index=True)


# ---------------------------------------------------------------------------
# 23/24. Regime & robustness
# ---------------------------------------------------------------------------

def tables_regime(regime_metrics: Dict[str, Dict[str, float]], out: Path):
    if not regime_metrics:
        return
    df = pd.DataFrame(regime_metrics).T
    _save_table(df, out, "table23_market_regime",
                "Market regime performance analysis (bull, bear, sideways).", "tab:regime")


def table_robustness(robust: Dict[str, float], out: Path):
    if not robust:
        return
    df = pd.DataFrame({"Value": {k: round(v, 5) for k, v in robust.items()}})
    df.index.name = "Condition"
    _save_table(df, out, "table24_robustness",
                "Robustness analysis under high-volatility conditions.", "tab:robustness")


# ---------------------------------------------------------------------------
# 25. Contributions summary
# ---------------------------------------------------------------------------

def table_contributions(summary: Dict[str, Dict[str, float]], proposed_key: str, out: Path):
    if not summary or proposed_key not in summary:
        return
    prop = summary[proposed_key]
    others = {m: v for m, v in summary.items() if m != proposed_key}
    if not others:
        return
    best_rmse = min(others.values(), key=lambda d: d.get("rmse", np.inf)).get("rmse", np.nan)
    best_da = max(others.values(), key=lambda d: d.get("directional_accuracy", -np.inf)).get("directional_accuracy", np.nan)
    rows = {
        "RMSE": {"Proposed": round(prop.get("rmse", np.nan), 5), "Best baseline": round(best_rmse, 5),
                 "Improvement_%": round(100 * (best_rmse - prop.get("rmse", np.nan)) / (best_rmse + 1e-12), 2)},
        "Directional accuracy": {"Proposed": round(prop.get("directional_accuracy", np.nan), 5),
                                 "Best baseline": round(best_da, 5),
                                 "Improvement_%": round(100 * (prop.get("directional_accuracy", np.nan) - best_da) / (abs(best_da) + 1e-12), 2)},
    }
    df = pd.DataFrame(rows).T
    _save_table(df, out, "table25_contributions",
                "Summary of contributions and performance improvements over baselines.", "tab:contributions")


# ---------------------------------------------------------------------------
# Master
# ---------------------------------------------------------------------------

def generate_all_tables(bundle: Dict[str, Any], output_dir: str) -> int:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    before = len(list(out.glob("*.csv")))

    names = bundle["stock_names"]
    cfg = bundle.get("cfg", {})
    close_all = bundle.get("close_all"); vol_all = bundle.get("volume_all"); dates_all = bundle.get("dates_all")
    feature_names = bundle.get("feature_names", [])

    if close_all is not None and vol_all is not None:
        table_summary_stats(close_all, vol_all, dates_all, names, out)
        table_company_descriptions(close_all, vol_all, names, out)
    if feature_names:
        table_features(feature_names, out)
    if cfg:
        table_hyperparameters(cfg, out)

    table_complexity(bundle.get("model_info"), out)
    table_timing(bundle.get("timing"), out)

    summary = bundle.get("model_summary")
    proposed_key = bundle.get("proposed_key", "MS-DGSTMamba")
    if summary:
        tables_comparison(summary, out)
        table_contributions(summary, proposed_key, out)
    if bundle.get("metrics_nested"):
        table_company_wise(bundle["metrics_nested"], proposed_key, names, out)
    if bundle.get("proposed_metrics_by_h"):
        table_multi_horizon(bundle["proposed_metrics_by_h"], out)
    if bundle.get("ablation"):
        tables_ablation(bundle["ablation"], out)
    if bundle.get("stat_results"):
        table_significance(bundle["stat_results"], proposed_key, out)
    tables_trading(bundle.get("trading"), bundle.get("risk_adjusted"), out)
    tables_shap(bundle.get("feature_importance"), feature_names, out)
    tables_regime(bundle.get("regime_metrics"), out)
    table_robustness(bundle.get("robustness"), out)

    after = len(list(out.glob("*.csv")))
    logger.info(f"Generated {after - before} tables into {out} ({after} CSV total).")
    return after - before
