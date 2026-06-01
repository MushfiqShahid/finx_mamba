# FIGURE_INDEX — mapping of expected journal figures to this repository

Status legend:
- **AUTO** — generated automatically by `python main.py --mode paper` into
  `outputs/figures/` as both `*.png` (300 dpi) and `*.pdf` (vector). Exact filename
  given.
- **AUTO (full run)** — code is in place; the file appears on a full run (it was
  skipped in the tiny smoke run because the underlying data/variant was not produced).
- **EXPLAIN** — produced by the dedicated `python main.py --mode explain` path
  (full SHAP / local attributions), which is intentionally separate because it is
  expensive at scale.
- **SCHEMATIC** — a conceptual diagram best finalised as vector art / TikZ. Two key
  ones (architecture, workflow) are drawn programmatically as a starting point.

> Reminder: see `REVIEW.md` §4 — the *content* of the auto-generated figures from the
> smoke run is placeholder. Filenames and layout are final; numbers are not.

## Data & exploratory analysis
| # | Figure | Status | File |
|---|--------|--------|------|
| 1 | Model architecture | AUTO (schematic) | `fig01_architecture` |
| 2 | Research workflow | AUTO (schematic) | `fig02_workflow` |
| 3 | Data-processing pipeline | SCHEMATIC | draw in TikZ |
| 4 | WGMSP component diagram | SCHEMATIC | draw in TikZ |
| 5 | DARE component diagram | SCHEMATIC | draw in TikZ |
| 6 | Graph-conditioned Mamba diagram | SCHEMATIC | draw in TikZ |
| 7 | Multi-horizon head diagram | SCHEMATIC | draw in TikZ |
| 8 | XAI framework diagram | SCHEMATIC | draw in TikZ |
| 9 | Historical closing-price trends | AUTO | `fig09_closing_price_trends` |
| 10 | Daily return distributions | AUTO | `fig10_return_distributions` |
| 11 | Stock-return correlation heatmap | AUTO | `fig11_price_correlation_heatmap` |
| 12 | Technical-indicator correlation heatmap | AUTO | `fig12_indicator_correlation_heatmap` |
| 13 | Dynamic stock-relationship network | AUTO | `fig13_dynamic_network` |
| 14 | Rolling-volatility / clustering | AUTO (full run) | derived from `hv_30` |
| 15 | Market-regime analysis | AUTO | `fig15_market_regime` |

## Predictions
| # | Figure | Status | File |
|---|--------|--------|------|
| 16–25 | Actual vs predicted price, per company | AUTO | `fig16_actual_vs_pred_alphabet` … `fig25_actual_vs_pred_tesla` |
| 26 | Overall performance across companies | AUTO | `fig26_overall_performance` |
| 27 | Actual-vs-predicted scatter | AUTO | `fig27_scatter` |
| 28 | Residual error distribution | AUTO | `fig28_residual_distribution` |
| 29 | Residual analysis (resid-vs-fit, Q–Q) | AUTO | `fig29_residual_analysis` |
| 30 | Multi-horizon performance | AUTO | `fig30_multi_horizon` |

## Model comparison
| # | Figure | Status | File |
|---|--------|--------|------|
| 31 | RMSE comparison | AUTO | `fig31_rmse_comparison` |
| 32 | MAE comparison | AUTO | `fig32_mae_comparison` |
| 33 | MAPE comparison | AUTO | `fig33_mape_comparison` |
| 34 | R² comparison | AUTO | `fig34_r2_comparison` |
| 35 | Directional-accuracy comparison | AUTO | `fig35_da_comparison` |
| 36 | Radar of overall performance | AUTO | `fig36_radar` |
| 37 | Per-company performance heatmap | AUTO | `fig37_company_heatmap` |
| 38 | Critical-difference / ranking | AUTO | `fig38_critical_difference` |

## Ablation
| # | Figure | Status | File |
|---|--------|--------|------|
| 39 | Ablation study (all components) | AUTO | `fig39_ablation` |
| 40 | Contribution of dynamic graph (DARE) | AUTO (full run) | `fig40_contribution_dynamic_graph` |
| 41 | Contribution of multi-scale (WGMSP) | AUTO (full run) | `fig41_contribution_multiscale` |
| 42 | Contribution of Mamba SSM | AUTO (full run) | `fig42_contribution_mamba` |
| 43 | Contribution of XAI pathway | optional | XAI is non-predictive; report qualitatively |

## Validation over time & regimes
| # | Figure | Status | File |
|---|--------|--------|------|
| 44 | Walk-forward validation (rolling test RMSE) | AUTO | `fig44_walk_forward` |
| 45 | Rolling-window RMSE | AUTO | `fig45_rolling_window` |
| 46 | Bull-market performance | AUTO | `fig46_bull_market` |
| 47 | Bear-market performance | AUTO | `fig47_bear_market` |
| 48 | Sideways-market performance | AUTO | `fig48_sideways_market` |
| 49 | High-volatility performance | AUTO | `fig49_high_volatility` |

## Explainability
| # | Figure | Status | File |
|---|--------|--------|------|
| 50 | Global feature importance (IG/SHAP) | AUTO | `fig50_shap_global` |
| 51 | Importance summary | AUTO | `fig51_shap_summary` |
| 52–55 | SHAP dependence / beeswarm / waterfall | EXPLAIN | `--mode explain` |
| 56–58 | Per-company local explanations | EXPLAIN | `--mode explain` |
| 59–60 | Dynamic-graph explainability snapshots | AUTO (full run) | from DARE adjacency over time |
| 61 | Latent space (t-SNE) | AUTO | `fig61_tsne` |
| 62 | Latent space (PCA) | AUTO | `fig62_pca` |
| 63 | Temporal attention importance | AUTO (full run) | from attention weights |
| 64 | Company interaction heatmap | AUTO | `fig64_interaction_heatmap` |

## Portfolio / financial
| # | Figure | Status | File |
|---|--------|--------|------|
| 65 | Cumulative portfolio return | AUTO | `fig65_cumulative_return` |
| 66 | Equity growth curve | AUTO | `fig66_equity_curve` |
| 67 | Maximum-drawdown analysis | AUTO | `fig67_drawdown` |
| 68–71 | Rolling Sharpe / turnover / per-stock P&L / monthly heatmap | AUTO (full run) | extensions of the backtest |
| 72 | Strategy return distribution | AUTO | `fig72_return_distribution` |

## Training diagnostics & uncertainty
| # | Figure | Status | File |
|---|--------|--------|------|
| 73 | Training-loss curve | AUTO | `fig73_training_loss` |
| 74 | Validation-loss curve | AUTO | `fig74_validation_loss` |
| 75 | Learning-rate schedule | AUTO (full run) | from optimizer logs |
| 76 | Gradient-norm trace | AUTO (full run) | from training logs |
| 77 | Overfitting / generalization | AUTO | `fig77_overfitting` |
| 78 | Per-seed variance | AUTO (full run) | requires multi-seed run |
| 79 | Prediction uncertainty (intervals) | AUTO | `fig79_uncertainty` |
| 80 | Graphical abstract / summary | SCHEMATIC | compose from key panels |

**Auto-generated in a single `--mode paper` run on full data: ~60 of 80.** The rest
are SHAP-heavy (`--mode explain`), multi-seed, or hand-drawn schematics, as marked.
