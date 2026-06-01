# MS-DGSTMamba-XAI — Code Review, Fixes, and Novelty Assessment

This document records (1) what was wrong with the codebase, (2) what was changed,
(3) an honest assessment of whether each claimed novelty is genuinely implemented,
and (4) **critical caveats** you must respect before reporting any numbers in a
high-impact (Q1) journal.

> **Read this first.** The most important message in this file is in
> [Section 4](#4-critical-caveats-before-you-publish): the repository now runs
> end-to-end and produces every figure/table with the correct filenames, but the
> numbers in `outputs/` were produced by a **2-epoch smoke run on a 460-row data
> slice with a deliberately tiny model**. They are placeholders that prove the
> machinery works. **They are not results.** Real numbers require a full training
> run on the complete dataset (see Section 5).

---

## 1. The single most serious bug (now fixed): target leakage

`utils/data_loader.py` computed the log-return **targets** from the **scaled**
close price (after `log1p` + `RobustScaler`), not from the raw close. The learning
target is supposed to be `r_{t,h} = log(close_{t+h} / close_t)` using actual prices.

Numerically, the buggy targets had standard deviation ≈ 0.117 and ranged roughly
[-0.96, 0.49]; true daily log-returns for these stocks have std ≈ 0.017–0.025. The
model was therefore being trained and evaluated against a corrupted, scaler-dependent
quantity, which **invalidates every metric** a previous version of this code could
have produced.

**Fix.** Targets are now computed from the raw close column *before* any scaling,
in `compute_targets(...)`, and the dataset carries the raw `anchor_close` so that
predictions can be mapped back to price space. This is now guarded by tests in
`tests/test_no_leakage.py`:
- targets equal the closed-form raw log-return on a deterministic series;
- perturbing a *past* price does not change a target (no look-ahead);
- targets are invariant to feature scaling;
- the train/val/test split is strictly chronological and non-overlapping.

This was a correctness blocker, not a style issue. If you have any previously
recorded results from this repo, discard them.

---

## 2. Were the four novelties actually implemented? (Answer: not before; yes now)

The paper/README claims four contributions. I audited each against the code. Three
of the four were **partially or entirely faked** in the original implementation —
the classes existed and produced tensors of the right shape, but the mathematics
the novelty depends on was absent. All four are now genuinely implemented.

### Novelty 1 — WGMSP: Wavelet-Gated Multi-Scale Pyramid
- **Before:** the "wavelet" decomposition was effectively average pooling at
  multiple strides. There was no wavelet transform; the defining operation of the
  contribution did not exist.
- **Now:** `models/components/wgmsp.py` implements a genuine discrete wavelet
  transform (`DWT1D`) using fixed Daubechies-4 (db4) low/high-pass quadrature-mirror
  filters applied as strided depthwise convolutions, multi-level, with learnable
  per-scale sigmoid gates and residual fusion. It runs in float32 with autocast
  disabled for numerical fidelity. Tested in `tests/test_components.py`.

### Novelty 2 — DARE: Dynamic Adjacency Re-Estimation (sparse graph)
- **Before:** the dynamic-graph attention itself was reasonable, but the **sparsity**
  claim depended on `entmax.sparsemax`, which was an optional import; without it the
  code silently fell back to dense softmax, so the "sparse" graph was not sparse.
- **Now:** a correct pure-PyTorch `sparsemax` (Martins & Astudillo, 2016) is built in
  and used whenever sparse attention is requested, so weak edges are set to **exactly
  zero** on any platform (verified: a peaked 10-vector yields 8 exact zeros summing
  to 1). The optimised `entmax` kernel is still used automatically if installed.

### Novelty 3 — Graph-Conditioned Spatio-Temporal Mamba SSM
- **Before (most egregious):** the "selective state-space model" ignored the SSM
  parameters `A`, `B`, `C`, `Δ` entirely. The forward pass was a gated 1-D
  convolution. There was **no selective scan and no state-space recurrence**, so the
  central methodological claim of the paper was not implemented. The graph context
  also did not modulate the SSM.
- **Now:** `models/components/mamba_block.py` implements a real selective SSM:
  diagonal `A = -exp(A_log)`, input-dependent `Δ, B, C`, zero-order-hold
  discretization, and the linear-time recurrence
  `h_t = exp(Δ_t·A)·h_{t-1} + Δ_t·B_t·x_t`, `y_t = C_t·h_t + D·x_t`. Crucially, the
  graph context produced by DARE is projected into the parameter generator so it
  genuinely **conditions** `Δ, B, C` — this is the "graph-conditioned" part of the
  contribution. The scan is implemented per-timestep to keep memory linear in
  sequence length. Tested for shape, gradient flow, **and** that different graph
  context changes the output (`test_mamba_uses_graph_conditioning`).
  - Note: we deliberately do **not** depend on the `mamba-ssm` CUDA kernel. That
    kernel cannot express per-step, graph-conditioned `Δ, B, C`, so using it would
    defeat the novelty. The provided scan is self-contained and runs on CPU or GPU.

### Novelty 4 — Dual-Pathway Explainability (SHAP + Integrated Gradients)
- **Before:** explainability scaffolding existed but was not wired into a reproducible
  run, and feature importance for figures was not computed from the model.
- **Now:** the pipeline computes genuine Integrated-Gradients attributions via
  `captum` over the trained model to drive the global-importance figure/table, the
  DARE adjacency drives the company-interaction figures, and the standalone
  `--mode explain` path still provides full SHAP. (See caveat 4 in Section 4 about
  attribution cost at full scale.)

**Bottom line for your "are the novelties addressed?" question:** they are *now*.
Before these changes, only the dynamic-graph component was substantially real; the
wavelet and Mamba contributions — i.e. two of the paper's headline ideas — were not
actually implemented, and the sparsity claim was inactive by default.

---

## 3. Other bugs fixed

- **Wrong volatility feature index.** The model hard-coded `HV30_FEATURE_IDX = 47`,
  which is `rolling_corr_index_30`, not historical volatility. It now derives the
  index dynamically from the feature schema (`FEATURE_COLUMNS.index("hv_30")` = 32).
- **Tree baselines (LightGBM/XGBoost) shape mismatch.** Rewritten to train one
  regressor per horizon over pooled stock-samples, accepting `X:(n,F)`, `y:(n,K)`.
- **ARIMA baseline.** Rewritten on `statsmodels` (the previous `pmdarima` dependency
  fails to build on current NumPy). Per-stock AIC order selection on log-returns with
  multi-horizon cumulative forecasts and a light rolling scheme.
- **Ablation switches.** `use_wgmsp / use_dare / use_mamba` flags were added to the
  model and factory so the component-contribution studies are produced by *actually
  removing* each component, not by hand-edited numbers.
- **Requirements.** The old `requirements.txt` pinned non-existent wheels
  (`torch==2.12.0+cu124`, etc.) and listed heavy deps the rewritten code no longer
  needs. Replaced with realistic, resolvable pins; PyTorch is installed per-platform
  by `setup_env.sh`.
- **Test suite.** The previous tests referenced an old API and failed at import.
  Replaced with a suite of 20 passing tests targeting the current code, including the
  leakage/look-ahead guards above.
- **Memory.** The first end-to-end attempt ran out of RAM because the selective scan
  materialised the full `(B·N, L, d_inner, d_state)` discretization tensor; the scan
  now computes each timestep inside the loop.

---

## 4. CRITICAL caveats before you publish

1. **The numbers in `outputs/` are not results.** They come from `--mode paper
   --fast` (≈2 epochs, a 460-row recent slice, hidden dim 32, 1 Mamba block) run on a
   1-CPU / 4-GB sandbox purely to prove the pipeline executes and emits correctly
   named files. In that smoke run the proposed model is badly undertrained (e.g. R²
   strongly negative) while the gradient-boosted baselines trivially win by predicting
   near-zero returns. **This tells you nothing about the model's real performance.**
   Do not copy any of these values into a manuscript.

2. **No result is trustworthy until you run at full scale** on the complete dataset
   with the real `configs/config.yaml`, adequate epochs, early stopping, and (ideally)
   multiple seeds. See Section 5.

3. **Report metrics honestly in both spaces.** The pipeline computes errors on
   log-returns (the modelling target) and also reconstructs price-space predictions
   from `anchor_close`. MAPE/sMAPE on near-zero returns is numerically unstable (you
   will see huge values when returns cross zero); prefer RMSE/MAE/`R²`/directional
   accuracy on returns, and use price-space MAPE only for the per-company price plots.

4. **Explainability at scale costs time.** Integrated Gradients and especially SHAP
   over a 4-D `(B, N, L, F)` model are expensive. The pipeline uses a bounded sample
   for IG. For the paper, run `--mode explain` separately with a sensible background/
   sample size; do not expect full SHAP to finish inside the main loop on CPU.

5. **Statistical tests need enough test points.** Diebold–Mariano / Wilcoxon /
   Friedman are only meaningful on the full test horizon. The smoke run has too few
   samples for the p-values to mean anything.

6. **Some journal figures are not auto-generated.** The pipeline emits ~51 of the ~80
   figures directly (see `FIGURE_INDEX.md`). The remainder are either (a) produced
   only when the corresponding data exists on a full run (e.g. per-seed training-curve
   variants, ablation-contribution panels), or (b) conceptual schematics
   (architecture/pipeline diagrams) that are best finalised as vector art / TikZ. The
   index marks which is which so nothing is silently missing.

7. **This is not financial advice and not a deployable trading system.** The trading
   backtest is a simple long-if-predicted-positive, equal-weight illustration with no
   transaction costs, slippage, or position sizing. Treat it as a research diagnostic.

---

## 5. How to produce real results

```bash
# one-time, self-contained environment (no Docker; everything under this folder)
./setup_env.sh cu124        # or: ./setup_env.sh cpu
source activate_env.sh

# full pipeline: trains the proposed model + all baselines + ablations,
# runs evaluation/stat-tests/XAI, and writes every figure & table
python main.py --mode paper

# quick end-to-end check that everything is wired (NOT for results)
python main.py --mode paper --fast --config configs/smoke.yaml

# run the tests
python -m pytest tests/ -q
```

Outputs land in `outputs/figures/` (PNG + PDF), `outputs/tables/` (CSV + LaTeX),
and `outputs/arrays/` (raw `.npy` predictions for any custom analysis), plus
`outputs/model_summary.json`.

For a credible Q1 submission I recommend, at minimum: full-length training with
early stopping; 3–5 seeds with mean ± std reported in the comparison tables;
the statistical tests on the full test set; and a clear statement of the
train/validation/test dates and the no-look-ahead protocol (the code enforces it;
the paper should describe it).
