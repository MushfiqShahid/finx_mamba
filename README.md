# MS-DGSTMamba-XAI

> ## ⓘ START HERE (updated build)
> This repository has been debugged and made runnable end-to-end. Before anything
> else, read **[`REVIEW.md`](REVIEW.md)** — it documents a critical target-leakage
> fix, which of the four novelties were previously not actually implemented (now
> all genuine), and **why the numbers currently in `outputs/` are placeholders from
> a tiny smoke run, not results.**
>
> **Self-contained setup (no Docker; everything lives under this folder):**
> ```bash
> ./setup_env.sh cu124      # GPU (CUDA 12.4); use ./setup_env.sh cpu for CPU
> source activate_env.sh
> python main.py --mode paper            # full pipeline: models + figures + tables
> python main.py --mode paper --fast     # quick wiring check (NOT for results)
> python -m pytest tests/ -q             # 20 correctness tests
> ```
> 
> If you want GPU support, run `./setup_env.sh cu124` (or `cu121` / `cu118`) and ensure an NVIDIA driver is installed so `nvidia-smi` is available.
> The pipeline reads `training.device` from `configs/config.yaml` and will automatically use CUDA when it is available.
> `setup_env.sh` installs a project-local Python 3.12.10 (via pyenv into `./.pyenv`)
> and a project-local virtualenv (`./.venv`); deleting this folder removes the entire
> environment with zero system impact.
>
> **Outputs:** `outputs/figures/` (PNG+PDF), `outputs/tables/` (CSV+LaTeX),
> `outputs/arrays/` (raw `.npy` predictions). Figure/table coverage and exact
> filenames are mapped in **[`FIGURE_INDEX.md`](FIGURE_INDEX.md)** and
> **[`TABLE_INDEX.md`](TABLE_INDEX.md)**.

---


**Multi-Scale Dynamic Graph Spatio-Temporal Mamba with Explainable AI**  
*A novel deep learning architecture for multi-horizon stock return prediction*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2025-b31b1b.svg)](https://arxiv.org)

---

## Abstract

We present **MS-DGSTMamba-XAI**, a unified framework that addresses four long-standing challenges in data-driven financial forecasting: (i) the multi-scale nature of price dynamics, (ii) the time-varying topology of inter-stock dependencies, (iii) efficient long-range temporal modelling, and (iv) the opacity of neural predictions. Our architecture integrates a **Wavelet-Gated Multi-Scale Pyramid (WGMSP)** for adaptive frequency decomposition, a **Dynamic Adjacency Re-Estimation (DARE)** module for volatility-conditioned sparse graph construction, a **Conditioned Mamba SSM** that fuses graph context into selective state-space dynamics, and a **Dual-Pathway XAI** system combining SHAP GradientExplainer with Captum Integrated Gradients. Trained with a compound loss — balancing point accuracy, directional agreement, pairwise ranking, and risk-adjusted return — the model is evaluated against ten competitive baselines across six metric families and three statistical significance tests.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Novel Contributions](#novel-contributions)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Feature Engineering](#feature-engineering)
- [Training Configuration](#training-configuration)
- [Loss Function](#loss-function)
- [Evaluation Suite](#evaluation-suite)
- [Baselines](#baselines)
- [Explainability](#explainability)
- [Graceful Degradation](#graceful-degradation)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

---

## Architecture Overview and View
<img width="1536" height="1024" alt="yyyy" src="https://github.com/user-attachments/assets/18554672-088e-4cdc-94c9-e570b97b6813" />


```
Input  (B, N, L, F)
  │
  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  WGMSP  ·  Wavelet-Gated Multi-Scale Pyramid                                │
│  db4 DWT · J=4 levels · learnable sigmoid gates per sub-band                │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │ multi-scale embeddings
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  DARE  ·  Dynamic Adjacency Re-Estimation                                   │
│  rank-16 bilinear · sparsemax attention · volatility conditioning           │
└──────────────────────┬──────────────────────────────────────────────────────┘
                       │ A(t) ∈ ℝ^{N×N}  (sparse, time-varying)
                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Conditioned Mamba  ·  Graph-Context State-Space Model                      │
│  selective SSM · graph context broadcast → Δ, B, C modulation               │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │ latent representations
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Multi-Horizon Output Heads  ·  K=4 MLP heads                               │
│  horizons h ∈ {1, 5, 10, 21} trading days                                  │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
  Output  (B, N, K)  ←  log-return predictions per stock per horizon
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Dual-Pathway XAI                                                           │
│  SHAP GradientExplainer  ·  Captum Integrated Gradients (n_steps=50)        │
│  DARE attention heatmaps  ·  networkx force-directed graph                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Tensor dimensions:**  
`B = 32` (batch size) · `N = 10` (stocks) · `L = 60` (lookback days) · `F = 67` (features) · `K = 4` (horizons)

---

## Novel Contributions

### 1 · Wavelet-Gated Multi-Scale Pyramid (WGMSP)

Standard multi-scale approaches apply fixed filter banks or pooling hierarchies, treating all frequency sub-bands equally. WGMSP applies a **Daubechies-4 discrete wavelet transform** at J=4 decomposition levels, yielding one approximation sub-band and four detail sub-bands per input channel. Each sub-band is passed through an independent **learnable sigmoid gate**, enabling the model to dynamically suppress noise-dominated scales (e.g., intraday microstructure in daily data) while amplifying informative scales (e.g., weekly momentum or monthly trend). The gated multi-scale representations are concatenated before being passed downstream, giving the model simultaneous access to the full frequency hierarchy without a fixed inductive bias over which scales matter.

### 2 · Dynamic Adjacency Re-Estimation (DARE)

Graph-based stock models commonly rely on static correlation matrices computed over rolling windows, which fail to capture abrupt structural breaks and regime transitions. DARE re-estimates the inter-stock adjacency matrix at every forward pass using a **rank-16 low-rank bilinear form** over learned stock embeddings:

```
A(t) = sparsemax( E · W_Q · W_K^T · E^T / √d_k + φ(σ(t)) )
```

where `E ∈ ℝ^{N×d}` are stock embeddings, `W_Q, W_K ∈ ℝ^{d×16}` are the low-rank projection matrices, and `φ(σ(t))` is a volatility-conditioning term derived from realised variance. **Sparsemax** replaces softmax, producing a genuinely sparse adjacency matrix that sets weak connections to exactly zero, improving interpretability and reducing message-passing noise.

### 3 · Graph-Context Conditioned Mamba SSM

The Mamba selective state-space model achieves sub-quadratic sequence modelling by making its transition parameters `(Δ, B, C)` input-dependent. We extend this by **broadcasting the DARE adjacency matrix as a conditioning signal** into the SSM parameter generators:

```
Δ_i = f_Δ(x_i, A(t))
B_i = f_B(x_i, A(t))
C_i = f_C(x_i, A(t))
```

This couples graph-relational structure with temporal dynamics within a single forward pass, without the computational overhead of separate graph convolution layers. The conditioning preserves Mamba's linear-time complexity while propagating cross-stock dependencies through the SSM's hidden state.

### 4 · Dual-Pathway Post-Hoc Explainability

A single attribution method can exhibit method-specific failure modes (gradient saturation for IG, kernel approximation error for SHAP). We deploy **both SHAP GradientExplainer and Captum Integrated Gradients** simultaneously and cross-validate their feature rankings via Spearman rank correlation. Divergence between the two methods flags potentially unreliable attributions for practitioner review. DARE attention matrices are separately visualised as time-stamped heatmaps and force-directed graphs, making the learned market microstructure interpretable to both researchers and domain practitioners.

---

## Repository Structure

```
ms_dgstmamba/
├── configs/
│   └── config.yaml                  # All hyperparameters (single source of truth)
│
├── data/                            # Place raw NASDAQ CSVs here
├── processed_data/                  # Generated by --mode preprocess
│
├── outputs/
│   ├── training/                    # Checkpoints, training logs, TensorBoard
│   ├── evaluation/                  # Metric tables (CSV + LaTeX)
│   ├── figures/                     # Publication-ready figures (PDF + PNG)
│   └── explanations/                # SHAP values, IG attributions, attention maps
│
├── models/
│   ├── novel_architecture.py        # MSDGSTMambaXAI — top-level model class
│   └── components/
│       ├── wgmsp.py                 # Wavelet-Gated Multi-Scale Pyramid
│       ├── dare.py                  # Dynamic Adjacency Re-Estimation
│       ├── mamba_block.py           # Conditioned Mamba SSM block
│       └── output_heads.py          # Multi-horizon MLP prediction heads
│
├── models/baselines/
│   ├── lstm.py                      # LSTM encoder-decoder
│   ├── gru.py                       # GRU encoder-decoder
│   ├── bilstm.py                    # Bidirectional LSTM
│   ├── transformer.py               # Vanilla Transformer
│   ├── informer.py                  # Informer (ProbSparse attention)
│   ├── tft.py                       # Temporal Fusion Transformer
│   ├── nhits.py                     # N-HiTS
│   ├── lightgbm_model.py            # LightGBM wrapper
│   ├── xgboost_model.py             # XGBoost wrapper
│   └── arima_model.py               # ARIMA baseline
│
├── training/
│   ├── losses.py                    # CompoundLoss (Huber + Dir + Rank + Sharpe)
│   ├── callbacks.py                 # EarlyStopping, ModelCheckpoint, LRMonitor
│   ├── trainer.py                   # Mixed-precision trainer with curriculum
│   └── train.py                     # CLI training entry point
│
├── evaluation/
│   ├── metrics.py                   # MAE, RMSE, DA, Sharpe, Calmar, MCC, …
│   ├── statistical_tests.py         # Diebold-Mariano (HAC), Wilcoxon, Nemenyi
│   └── evaluate.py                  # Full evaluation orchestrator
│
├── explainability/
│   ├── shap_analysis.py             # SHAP GradientExplainer pipeline
│   ├── integrated_gradients.py      # Captum IG (n_steps=50, baseline=zero)
│   ├── attention_viz.py             # DARE heatmaps + networkx graph export
│   └── explain.py                   # XAI orchestrator
│
├── visualization/
│   ├── plots.py                     # 11 publication figure types
│   └── tables.py                    # LaTeX table generators
│
├── utils/
│   ├── preprocessing.py             # CSV parsing, alignment, train/val/test splits
│   ├── feature_engineering.py       # 67 features including HMM regime labels
│   ├── data_loader.py               # MultiStockScaler, StockDataset, DataLoader
│   ├── seed.py                      # Global reproducibility seeding
│   └── logging_utils.py             # Structured logging + TensorBoard writer
│
├── tests/                           # pytest test suite — 7 modules
│   ├── test_wgmsp.py
│   ├── test_dare.py
│   ├── test_mamba_block.py
│   ├── test_output_heads.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   └── test_preprocessing.py
│
├── main.py                          # Master pipeline orchestrator
├── requirements.txt
└── configs/
    └── config.yaml
```

---

## Installation

### Core dependencies

```bash
pip install -r requirements.txt
```

### Optional acceleration and XAI libraries

```bash
# Fast CUDA Mamba kernel (falls back to pure-PyTorch if absent)
pip install mamba-ssm

# GPU-accelerated DWT (falls back to average-pooling pyramid if absent)
pip install pytorch-wavelets

# Sparsemax attention in DARE (falls back to softmax if absent)
pip install entmax

# Integrated Gradients explainability
pip install captum

# SHAP attribution
pip install shap
```

> **Note:** The model is fully functional without any optional dependencies. See [Graceful Degradation](#graceful-degradation) for details on each fallback.

### Verify installation

```bash
python -c "import ms_dgstmamba; ms_dgstmamba.check_deps()"
```

---

## Data Preparation

Place one CSV file per stock in the `data/` directory. Each file must contain the following columns (case-insensitive):

| Column   | Type   | Description                         |
|----------|--------|-------------------------------------|
| `date`   | string | Trading date in `YYYY-MM-DD` format |
| `open`   | float  | Opening price                       |
| `high`   | float  | Intraday high                       |
| `low`    | float  | Intraday low                        |
| `close`  | float  | Adjusted closing price              |
| `volume` | int    | Daily trading volume                |

**Example directory layout:**

```
data/
├── AAPL.csv
├── MSFT.csv
├── GOOGL.csv
├── AMZN.csv
├── NVDA.csv
├── TSLA.csv
├── META.csv
├── NFLX.csv
├── AMD.csv
└── INTC.csv
```

Date alignment, missing value imputation, and forward-fill are handled automatically during preprocessing.

---

## Quick Start

### Full pipeline (preprocess → train → evaluate → explain → visualise)

```bash
python main.py --mode all --config configs/config.yaml
```

This single command runs all pipeline stages in sequence and writes all outputs to `outputs/`.

---

## CLI Reference

### Pipeline modes

```bash
# Preprocess raw CSVs → feature matrix
python main.py --mode preprocess

# Train the novel MS-DGSTMamba-XAI model
python main.py --mode train

# Train a single baseline
python main.py --mode train --baseline lstm
# Available: lstm | gru | bilstm | transformer | informer | tft | nhits | lightgbm | xgboost | arima

# Evaluate a trained model (produces metric tables and statistical test results)
python main.py --mode evaluate --model_path outputs/training/best_model.pt

# Generate XAI explanations (SHAP, IG, DARE attention maps)
python main.py --mode explain --model_path outputs/training/best_model.pt

# Generate publication figures and LaTeX tables
python main.py --mode visualize

# Train and evaluate all baselines sequentially
python main.py --mode benchmark

# Run the full pytest test suite
python main.py --mode test

# Full pipeline end-to-end
python main.py --mode all
```

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | `configs/config.yaml` | Path to configuration file |
| `--model_path` | — | Path to trained checkpoint (required for evaluate/explain) |
| `--baseline` | — | Baseline name (used with `--mode train`) |
| `--device` | `cuda` | Device: `cuda`, `cpu`, or `mps` |
| `--seed` | `42` | Global random seed for reproducibility |
| `--output_dir` | `outputs/` | Root output directory |
| `--no_xai` | `False` | Skip XAI computation during training |
| `--log_level` | `INFO` | Logging verbosity: `DEBUG`, `INFO`, `WARNING` |

---

## Feature Engineering

The 67-dimensional feature vector spans five semantic groups:

### Group 1 · Price & OHLCV (10 features)

| Feature | Description |
|---------|-------------|
| `log_close` | Log-transformed adjusted close |
| `log_volume` | Log-transformed volume |
| `log_return` | Daily log-return |
| `vwap` | Volume-weighted average price |
| `typical_price` | (H + L + C) / 3 |
| `price_range` | (H − L) / C |
| `open_close_ratio` | O / C |
| `high_close_ratio` | H / C |
| `low_close_ratio` | L / C |
| `volume_change` | Day-over-day volume change |

### Group 2 · Technical Indicators (30 features)

RSI(14), MACD(12,26,9), MACD signal, MACD histogram, Bollinger upper/mid/lower/width/pct(20,2), ATR(14), CCI(20), MFI(14), OBV, ADX(14), +DI, −DI, Stochastic %K/%D(14,3), Williams %R(14), Aroon up/down/osc(25), Ichimoku Tenkan/Kijun/SenkouA/SenkouB/Chikou, TRIX(15), KST(10,15,20,30,10,10,10,15), Ultimate Oscillator(7,14,28)

### Group 3 · Volatility Estimators (9 features)

| Feature | Description |
|---------|-------------|
| `hv5`, `hv10`, `hv21`, `hv63` | Historical volatility at 4 windows |
| `parkinson_vol` | Parkinson (H/L) estimator |
| `gk_vol` | Garman-Klass estimator |
| `rs_vol` | Rogers-Satchell estimator |
| `iv_proxy` | Implied volatility proxy (VIX-scaled) |
| `hv_ratio` | HV21 / HV63 (short/long vol ratio) |

### Group 4 · Cross-Stock Features (10 features)

Rolling 21-day Pearson correlations with each of the other N−1 stocks, lead-lag z-scores (stock return vs. index lag-1), and market beta computed via OLS over a 63-day window.

### Group 5 · Temporal & Regime Features (8 features)

Day-of-week dummies (Mon–Thu; Fri is the reference), month dummies (Jan–Nov), quarter dummies (Q1–Q3), and a 3-state **Hidden Markov Model (HMM)** regime label estimated on realised volatility (bull / bear / high-volatility). The HMM is fitted on the training split and applied sequentially to the validation and test splits to prevent look-ahead bias.

---

## Training Configuration

All hyperparameters are stored in `configs/config.yaml` and can be overridden on the CLI.

### Optimisation

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Optimizer | AdamW | Decoupled weight decay for better generalisation |
| Learning rate | 1 × 10⁻³ | Initial LR before warm-up |
| Weight decay | 1 × 10⁻⁴ | L2 regularisation |
| Scheduler | CosineAnnealingWarmRestarts | Escapes local minima; T₀=10, T_mult=2 |
| Max epochs | 200 | Upper bound; early stopping typically activates earlier |
| Early stopping patience | 15 | Epochs without validation improvement before halt |
| Gradient clipping | ‖g‖₂ ≤ 1.0 | Prevents gradient explosion in SSM layers |
| Mixed precision | bfloat16 | Memory efficient; numerically stable for SSM |
| Batch size | 32 | Fits comfortably on 16 GB VRAM |

### Curriculum Learning

Training begins with only the shortest horizon (`h = 1` day). One additional horizon is appended every 10 epochs until all four horizons (`h ∈ {1, 5, 10, 21}`) are active. This prevents the model from over-fitting to the easiest prediction target at the expense of longer-range accuracy.

```
Epoch   1–10:   h = {1}
Epoch  11–20:   h = {1, 5}
Epoch  21–30:   h = {1, 5, 10}
Epoch  31+:     h = {1, 5, 10, 21}
```

---

## Loss Function

The compound loss `L` combines four terms with fixed weights:

```
L = λ₁ · L_Huber + λ₂ · L_Dir + λ₃ · L_Rank + λ₄ · L_Sharpe
  =  1.0 · L_Huber + 0.5 · L_Dir + 0.1 · L_Rank + 0.05 · L_Sharpe
```

### Term definitions

**Huber loss** (point accuracy, δ=1.0):
```
L_Huber = { ½·(ŷ − y)²          if |ŷ − y| < δ
           { δ·(|ŷ − y| − ½·δ)  otherwise
```
Combines MSE smoothness near zero with MAE robustness to large errors.

**Directional loss** (sign agreement):
```
L_Dir = 1 − mean( sign(ŷ) == sign(y) )
```
Penalises incorrect directional predictions regardless of magnitude.

**Ranking loss** (pairwise cross-stock ordering):
```
L_Rank = mean_over_pairs max(0, −(ŷᵢ − ŷⱼ)(yᵢ − yⱼ))
```
Encourages the model to correctly rank stocks by expected return, which is directly relevant to long-short portfolio construction.

**Differentiable Sharpe loss** (risk-adjusted utility):
```
L_Sharpe = −(mean(r_strategy)) / (std(r_strategy) + ε)
```
where `r_strategy` are the simulated portfolio returns under the predicted signal. Directly optimises the financial objective rather than treating it as a post-hoc metric.

---

## Evaluation Suite

### Point accuracy

| Metric | Full Name |
|--------|-----------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error |
| sMAPE | Symmetric MAPE |
| R² | Coefficient of Determination |
| Theil's U | Relative forecast error vs. naïve random walk |

### Directional accuracy

| Metric | Full Name |
|--------|-----------|
| DA | Directional Accuracy (fraction of correct signs) |
| MCC | Matthews Correlation Coefficient |

### Financial metrics

| Metric | Full Name |
|--------|-----------|
| Sharpe | Annualised Sharpe Ratio (252 trading days) |
| MaxDD | Maximum Drawdown |
| AnnRet | Annualised Return |
| Calmar | Calmar Ratio (AnnRet / MaxDD) |

### Statistical significance

| Test | Null hypothesis | Use case |
|------|----------------|---------|
| Diebold-Mariano (HAC) | Equal predictive accuracy between two models | Pairwise model comparison |
| Wilcoxon signed-rank | Symmetric error distribution around zero | Non-parametric paired comparison |
| Friedman-Nemenyi | Equal performance across all models | Multi-model ranking |

All tests are reported at `α = 0.05` with Bonferroni correction for multiple comparisons.

---

## Baselines

Ten baselines span the major paradigm families in the literature:

| Model | Paradigm | Key characteristic |
|-------|----------|--------------------|
| LSTM | Sequence-to-sequence | Gated recurrence; canonical RNN benchmark |
| GRU | Sequence-to-sequence | Simplified gating; faster convergence than LSTM |
| BiLSTM | Sequence-to-sequence | Bidirectional context via forward + backward pass |
| Vanilla Transformer | Full attention | O(L²) self-attention; no domain-specific inductive bias |
| Informer | Sparse attention | ProbSparse attention; O(L log L) complexity |
| TFT | Temporal Fusion | Multi-horizon with static covariate fusion and interpretable attention |
| N-HiTS | Hierarchical interpolation | Multi-rate sampling with hierarchical prediction decomposition |
| LightGBM | Gradient boosting | Leaf-wise GBDT; strong tabular baseline |
| XGBoost | Gradient boosting | Regularised boosting with second-order gradient statistics |
| ARIMA | Classical statistical | Linear autoregressive baseline; tests for non-trivial signal |

---

## Explainability

### SHAP GradientExplainer

Computes feature attributions as the expected gradient × input over a background reference distribution sampled from the training set. Produces `(N, L, F)` attribution tensors per prediction, which are aggregated over time and stocks to yield per-feature importance scores at each horizon.

```bash
python main.py --mode explain --model_path outputs/training/best_model.pt
# Outputs: outputs/explanations/shap_values_h{1,5,10,21}.npy
#          outputs/explanations/shap_summary_plot.pdf
```

### Captum Integrated Gradients

Computes attributions by integrating gradients along a straight-line path from a zero baseline to the input over `n_steps=50` steps (Riemann sum approximation). Cross-validated against SHAP via Spearman rank correlation; divergence alerts are logged when `ρ < 0.6`.

```bash
# Outputs: outputs/explanations/ig_attributions_h{1,5,10,21}.npy
#          outputs/explanations/ig_convergence_deltas.csv
```

### DARE Attention Visualisation

The sparse adjacency matrix `A(t)` produced by DARE is visualised as:
- **Heatmaps**: N×N matrices over time, coloured by attention weight.
- **Force-directed graphs**: networkx layouts where edge thickness encodes attention weight and node colour encodes stock sector.

```bash
# Outputs: outputs/explanations/dare_heatmap_{date}.pdf
#          outputs/explanations/dare_graph_{date}.pdf
```

---

## Graceful Degradation

The full codebase is designed to run on CPU-only machines with no optional packages installed. Each optional dependency has a documented fallback:

| Package | Required for | Fallback behaviour |
|---------|--------------|-------------------|
| `mamba-ssm` | Fast CUDA Mamba kernel | `PureTorchMamba` — selective SSM reimplemented in native PyTorch; no CUDA dependency, ~3× slower |
| `pytorch-wavelets` | GPU-accelerated DWT | Average-pooling multi-scale pyramid; hierarchical structure preserved, but no true frequency decomposition |
| `entmax` | Sparsemax in DARE | Standard softmax attention; sparsity guarantee is relaxed, graph topology is denser |
| `captum` | Integrated Gradients | IG attribution step skipped with `WARNING`; SHAP attributions remain unaffected |
| `shap` | SHAP GradientExplainer | SHAP step skipped with `WARNING`; Captum IG attributions remain unaffected |

Fallbacks are logged at `INFO` level so the user is always aware of which components are running in degraded mode.

---

## Reproducibility

All stochastic elements are seeded globally via `utils/seed.py`:

```python
seed_everything(seed=42)
# Sets: torch, numpy, random, torch.cuda, torch.backends.cudnn
```

The following settings are enforced to maximise determinism:

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
```

Data splits are **time-ordered** (no shuffling across the train/val/test boundary) to prevent look-ahead bias:

```
Train:  70% (chronologically first)
Val:    15% (middle)
Test:   15% (chronologically last)
```

Preprocessing (scaling, HMM fitting) is fitted on the training split and applied to val/test using stored parameters. All random seeds, hyperparameters, and split boundaries are logged to `outputs/training/run_config.json` for each experiment.

---

## Citation

If you use this codebase or build on this work, please cite:

```bibtex
@article{ms_dgstmamba_xai2025,
  title     = {{MS-DGSTMamba-XAI}: Multi-Scale Dynamic Graph Spatio-Temporal
               Mamba with Explainable {AI} for Multi-Horizon Stock Return Prediction},
  author    = {[Authors]},
  journal   = {[Journal]},
  volume    = {[Volume]},
  number    = {[Issue]},
  pages     = {[Pages]},
  year      = {2025},
  doi       = {[DOI]},
  url       = {https://github.com/[repo]},
  note      = {Code available at \url{https://github.com/[repo]}}
}
```

---

## License

This project is released under the **MIT License**. See [`LICENSE`](LICENSE) for the full text.

---

## Acknowledgements

The Mamba SSM implementation draws on the original [state-spaces/mamba](https://github.com/state-spaces/mamba) repository. Wavelet decomposition uses [pytorch-wavelets](https://github.com/fbcotter/pytorch_wavelets). Explainability pipelines build on [SHAP](https://github.com/slundberg/shap) and [Captum](https://github.com/pytorch/captum). Financial metric implementations follow the conventions of [QuantStats](https://github.com/ranaroussi/quantstats).

---

*Maintained by \[Authors\] · Issues and pull requests welcome.*
