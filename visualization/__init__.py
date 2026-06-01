"""visualization/__init__.py — Plotting and table generation."""
from visualization.plots import (
    plot_pred_vs_actual,
    plot_residuals,
    plot_shap_bar,
    plot_correlation_heatmap,
    plot_training_curves,
    plot_dare_attention,
    plot_wavelet_decomposition,
    plot_rolling_rmse,
    plot_model_comparison,
    plot_mamba_attribution,
    plot_all,
)
from visualization.tables import (
    make_main_results_table,
    make_per_stock_table,
    make_dm_test_table,
    make_ablation_table,
)

__all__ = [
    "plot_pred_vs_actual",
    "plot_residuals",
    "plot_shap_bar",
    "plot_correlation_heatmap",
    "plot_training_curves",
    "plot_dare_attention",
    "plot_wavelet_decomposition",
    "plot_rolling_rmse",
    "plot_model_comparison",
    "plot_mamba_attribution",
    "plot_all",
    "make_main_results_table",
    "make_per_stock_table",
    "make_dm_test_table",
    "make_ablation_table",
]
