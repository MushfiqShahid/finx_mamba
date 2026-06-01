# TABLE_INDEX — mapping of expected journal tables to this repository

Status legend: **AUTO** = written by `python main.py --mode paper` into
`outputs/tables/` as `*.csv` and booktabs `*.tex`; **AUTO (full run)** = code present,
appears on a full run; **EXPLAIN** = produced by `--mode explain`.

> See `REVIEW.md` §4: numbers in the smoke-run CSVs are placeholders; structure is final.

| # | Table | Status | File |
|---|-------|--------|------|
| 1 | Dataset summary statistics | AUTO | `table01_summary_statistics` |
| 2 | Company descriptions & market characteristics | AUTO | `table02_company_descriptions` |
| 3 | Input features & technical indicators (67) | AUTO | `table03_input_features` |
| 4 | Hyperparameter configuration | AUTO | `table04_hyperparameters` |
| 5 | Computational complexity & model size | AUTO | `table05_complexity` |
| 6 | Comparison vs classical models | AUTO | `table06_vs_classical` |
| 7 | Comparison vs machine-learning models | AUTO | `table07_vs_ml` |
| 8 | Comparison vs deep-learning / SSM models | AUTO | `table08_vs_dl` |
| 9 | Company-wise performance (proposed) | AUTO | `table09_company_wise` |
| 10 | Multi-horizon results | AUTO | `table10_multi_horizon` |
| 11 | Ablation study (all components) | AUTO | `table11_ablation` |
| 12 | Ablation — dynamic graph (DARE) | AUTO (full run) | `table12_dynamic_graph` |
| 13 | Ablation — multi-scale (WGMSP) | AUTO (full run) | `table13_multiscale` |
| 14 | Ablation — Mamba SSM | AUTO (full run) | `table14_mamba` |
| 15 | Cross-validation across periods | AUTO (full run) | use `create_rolling_folds` in `utils/preprocessing.py` |
| 16 | Statistical significance (DM, Wilcoxon) | AUTO | `table16_significance` |
| 17 | Trading-strategy performance | AUTO | `table17_trading` |
| 18 | Risk-adjusted metrics | AUTO | `table18_risk_adjusted` |
| 19 | Inference / training time | AUTO | `table19_timing` |
| 20 | Global SHAP/IG importance ranking | AUTO | `table20_shap_global` |
| 21 | Company-specific importance | EXPLAIN | `--mode explain` |
| 22 | Key market factors (explainability) | AUTO | `table22_market_factors` |
| 23 | Market-regime performance | AUTO | `table23_market_regime` |
| 24 | Robustness under high volatility | AUTO | `table24_robustness` |
| 25 | Summary of contributions & improvements | AUTO | `table25_contributions` |

**Auto-generated on a full `--mode paper` run: 24 of 25** (Table 21 via `--mode
explain`). Tables 12–15 require, respectively, the ablation variants (now fixed) and a
rolling-fold cross-validation pass.
