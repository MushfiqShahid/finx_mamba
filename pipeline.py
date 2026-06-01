"""pipeline.py — End-to-end 'paper' pipeline for MS-DGSTMamba-XAI.

Trains the proposed model, all baselines and ablation variants on a single shared
chronological test set, computes every metric / statistical test / XAI artefact,
and renders the full figure and table suite with the paper's canonical filenames.

Run via:  python main.py --mode paper            (full, uses config.yaml)
          python main.py --mode paper --fast     (smoke run: few epochs, subset)

Nothing here fabricates results — every number comes from a real trained model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from loguru import logger

from utils.seed import set_seed
from utils.feature_engineering import FEATURE_COLUMNS
from utils.data_loader import build_dataloaders, MultiStockScaler
from utils.device import resolve_device_from_cfg
from models.novel_architecture import build_model, MSDGSTMambaXAI
from training.trainer import Trainer, build_optimizer, build_scheduler
from training.losses import build_criterion
from training.callbacks import EarlyStopping, ModelCheckpoint
from evaluation.metrics import (
    evaluate_all_metrics, compute_strategy_returns, sharpe_ratio, max_drawdown,
    annualized_return, calmar_ratio,
)
from evaluation.statistical_tests import run_all_statistical_tests

PROPOSED_KEY = "MS-DGSTMamba"


# ---------------------------------------------------------------------------
# Baseline factory
# ---------------------------------------------------------------------------

def _build_baseline(name: str, F: int, K: int, N: int, L: int) -> Optional[torch.nn.Module]:
    name = name.lower()
    from models.baselines.lstm import LSTMBaseline
    from models.baselines.gru import GRUBaseline
    from models.baselines.bilstm import BiLSTMBaseline
    from models.baselines.transformer import VanillaTransformer
    from models.baselines.informer import InformerBaseline
    from models.baselines.tft import TFTBaseline
    from models.baselines.nhits import NHiTSBaseline
    if name == "lstm":
        return LSTMBaseline(num_features=F, num_horizons=K, num_stocks=N)
    if name == "gru":
        return GRUBaseline(num_features=F, num_horizons=K, num_stocks=N)
    if name == "bilstm":
        return BiLSTMBaseline(num_features=F, num_horizons=K, num_stocks=N)
    if name == "transformer":
        return VanillaTransformer(num_features=F, num_horizons=K, num_stocks=N)
    if name == "informer":
        return InformerBaseline(num_features=F, num_horizons=K, num_stocks=N)
    if name == "tft":
        return TFTBaseline(num_features=F, num_horizons=K, num_stocks=N)
    if name == "nhits":
        return NHiTSBaseline(num_features=F, lookback=L, num_horizons=K, num_stocks=N)
    return None


# Display names for tables/figures
_DISPLAY = {
    "lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM", "transformer": "Transformer",
    "informer": "Informer", "tft": "TFT", "nhits": "N-HiTS",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "arima": "ARIMA",
}


def _train_torch(model, train_loader, val_loader, cfg, device, epochs, tag):
    loss_fn = build_criterion(cfg)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    cb = [EarlyStopping(patience=cfg["training"].get("early_stopping", {}).get("patience", 15)),
          ModelCheckpoint(checkpoint_dir="results/checkpoints", model_name=tag)]
    tr = Trainer(model=model.to(device), optimizer=opt, scheduler=sched, loss_fn=loss_fn,
                 device=device, cfg=cfg, callbacks=cb, checkpoint_name=tag)
    t0 = time.time()
    tr.fit(train_loader, val_loader, max_epochs=epochs)
    train_time = time.time() - t0
    return tr, train_time


@torch.no_grad()
def _predict_torch(trainer, loader):
    preds, targets, _ = trainer.predict(loader)
    return preds, targets


def _collect_tree_arrays(loader):
    """Flatten test loader to (n*N, F_last) features and (n*N, K) targets, plus shapes."""
    Xs, ys = [], []
    for x, y, _ in loader:
        xb = x[:, :, -1, :].reshape(-1, x.shape[-1]).numpy()   # last timestep
        yb = y.reshape(-1, y.shape[-1]).numpy()
        Xs.append(xb); ys.append(yb)
    if not Xs:
        ds = loader.dataset
        F = ds.X.shape[-1] if hasattr(ds, "X") else 1
        K = ds.y.shape[-1] if hasattr(ds, "y") else 1
        return np.zeros((0, F), dtype=np.float32), np.zeros((0, K), dtype=np.float32)
    X = np.concatenate(Xs, 0); Y = np.concatenate(ys, 0)
    return X, Y


def _aggregate_summary(metrics_nested: Dict[str, Any], names, h_idx_key=None) -> Dict[str, Dict[str, float]]:
    """Average each metric across stocks at the first horizon -> per-model summary."""
    summary = {}
    for mdl, md in metrics_nested.items():
        acc: Dict[str, List[float]] = {}
        for nm in names:
            if nm not in md:
                continue
            hk = sorted(md[nm].keys())[0] if h_idx_key is None else h_idx_key
            for k, v in md[nm].get(hk, {}).items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    acc.setdefault(k, []).append(v)
        summary[mdl] = {k: float(np.mean(vs)) for k, vs in acc.items()}
    return summary


def _proposed_by_horizon(y_true, y_pred, horizons, names) -> Dict[int, Dict[str, float]]:
    res = evaluate_all_metrics(y_pred, y_true, horizons, names)
    by_h: Dict[int, Dict[str, float]] = {}
    for k_idx, h in enumerate(horizons):
        acc: Dict[str, List[float]] = {}
        for nm in names:
            for met, v in res[nm].get(h, {}).items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    acc.setdefault(met, []).append(v)
        by_h[h] = {met: float(np.mean(vs)) for met, vs in acc.items()}
    return by_h


def _ig_feature_importance(model, loader, device, n_samples=8):
    """Integrated-Gradients feature importance (captum) for fig50/table20.

    Falls back to gradient×input on CPU if captum or GPU OOM occurs.
    Uses a small n_samples default to avoid VRAM exhaustion.
    """
    model.eval()
    xb = None
    for x, _, _ in loader:
        xb = x; break
    if xb is None:
        return None
    xb = xb[:max(1, min(n_samples, xb.shape[0]))]

    class Wrap(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):
            out = self.m(x)
            return out[:, :, 0].sum(dim=1, keepdim=True)

    # Try captum IG on the target device first
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from captum.attr import IntegratedGradients
        wrap = Wrap(model)
        ig = IntegratedGradients(wrap)
        attr = ig.attribute(xb.to(device), n_steps=8)
        imp = attr.abs().mean(dim=(0, 1, 2)).detach().cpu().numpy()
        return imp
    except Exception as e:
        logger.warning(f"captum IG failed ({type(e).__name__}); falling back to gradient×input on CPU.")

    # CPU fallback — moves model temporarily to avoid VRAM pressure
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cpu_model = model.cpu()
        wrap_cpu = Wrap(cpu_model)
        xb_cpu = xb.cpu().float().requires_grad_(True)
        out = wrap_cpu(xb_cpu).sum()
        out.backward()
        imp = (xb_cpu.grad * xb_cpu).abs().mean(dim=(0, 1, 2)).detach().numpy()
        model.to(device)  # restore model to original device
        return imp
    except Exception as e:
        logger.warning(f"Gradient×input fallback also failed ({type(e).__name__}); skipping feature importance.")
        model.to(device)
        return None


@torch.no_grad()
def _collect_embeddings(model, loader, device, max_points=600):
    model.eval()
    feats, labels, adj = [], [], None
    N = model.num_stocks
    try:
        for x, _, _ in loader:
            ex = model.get_attention_maps(x.to(device))
            fused = ex["fused"].detach().cpu().numpy()     # (B,N,H)
            if adj is None:
                adj = ex["adjacency"].detach().cpu().numpy().mean(0)  # (N,N)
            B = fused.shape[0]
            feats.append(fused.reshape(B * N, -1))
            labels.append(np.tile(np.arange(N), B))
            if sum(f.shape[0] for f in feats) >= max_points:
                break
    except Exception as e:
        logger.warning(f"Embedding collection failed ({type(e).__name__}): {e}")
    if not feats:
        return None, None, adj
    emb = np.concatenate(feats, 0)[:max_points]
    lab = np.concatenate(labels, 0)[:max_points]
    return emb, lab, adj


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def run_paper(cfg: Dict[str, Any], output_dir: Path, fast: bool = False,
              feature_dfs=None, stock_names=None, raw_dfs=None) -> Dict[str, Any]:
    set_seed(cfg["training"].get("seed", 42))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    tab_dir = output_dir / "tables"
    device = resolve_device_from_cfg(cfg)

    data_cfg = cfg["data"]
    horizons = data_cfg.get("horizons", [1, 5, 10, 21])
    L = data_cfg.get("lookback", 60)
    bs = cfg["training"].get("batch_size", 16)

    # ---- data ----
    if feature_dfs is None:
        from main import run_preprocess
        feature_dfs, stock_names = run_preprocess(cfg)
    names = stock_names

    if fast:
        # Smoke verification: use a recent slice + small batch so the full
        # pipeline (all models + ablations + every figure/table) runs quickly
        # on CPU. The full run (no --fast) uses all data and the real config.
        feature_dfs = [df.iloc[-460:] for df in feature_dfs]
        bs = min(bs, 16)
        logger.info(f"[fast] truncated to {len(feature_dfs[0])} rows/stock, batch={bs}")

    # Raw aligned close/volume for EDA + ARIMA (recomputed from feature_dfs close col)
    close_idx = FEATURE_COLUMNS.index("close")
    vol_idx = FEATURE_COLUMNS.index("volume")
    close_all = np.stack([df[FEATURE_COLUMNS].values[:, close_idx] for df in feature_dfs], axis=1)
    volume_all = np.stack([df[FEATURE_COLUMNS].values[:, vol_idx] for df in feature_dfs], axis=1)
    dates_all = feature_dfs[0].index.values
    T_all = close_all.shape[0]
    n_train = int(T_all * data_cfg.get("train_ratio", 0.70))
    n_val = int(T_all * data_cfg.get("val_ratio", 0.10))

    _use_gpu = device.type == "cuda" if hasattr(device, "type") else str(device).startswith("cuda")
    scaler = MultiStockScaler()
    train_loader, val_loader, test_loader = build_dataloaders(
        feature_dfs, scaler=scaler, lookback=L, horizons=horizons,
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.10),
        batch_size=bs,
        # pin_memory speeds up CPU->GPU transfers; num_workers enables async prefetch.
        # Both are disabled on CPU-only runs to avoid overhead.
        num_workers=cfg["training"].get("num_workers", 4 if _use_gpu else 0),
        pin_memory=_use_gpu,
    )
    F = len(FEATURE_COLUMNS); K = len(horizons); N = len(names)
    anchor_close = test_loader.dataset.anchor_close      # (n_samples, N) raw prices
    test_dates = test_loader.dataset.anchor_dates

    epochs = 2 if fast else cfg["training"].get("max_epochs", 150)
    baselines = (["lstm", "gru", "transformer"] if fast
                 else ["lstm", "gru", "bilstm", "transformer", "informer", "tft", "nhits"])
    do_trees = True
    do_arima = (not fast)

    predictions: Dict[str, np.ndarray] = {}
    timing: Dict[str, Dict[str, float]] = {}
    model_info: Dict[str, Dict[str, Any]] = {}

    # ---- proposed model ----
    logger.info("=== Training proposed MS-DGSTMamba ===")
    model = build_model(cfg)
    tr, ttime = _train_torch(model, train_loader, val_loader, cfg, device, epochs, "proposed")
    t0 = time.time()
    y_pred, y_true = _predict_torch(tr, test_loader)
    inf_time = time.time() - t0
    predictions[PROPOSED_KEY] = y_pred
    timing[PROPOSED_KEY] = {"train_time_s": round(ttime, 2), "inference_time_s": round(inf_time, 3)}
    model_info[PROPOSED_KEY] = {"parameters": int(model.count_parameters()),
                                "complexity": "O(N^2 + N*L)"}
    history = tr.history

    # embeddings + adjacency + IG importance from the trained proposed model
    emb, emb_lab, adjacency = _collect_embeddings(model, test_loader, device)
    feature_importance = _ig_feature_importance(model, test_loader, device)

    # ---- neural baselines ----
    for b in baselines:
        logger.info(f"=== Training baseline: {b} ===")
        try:
            bmodel = _build_baseline(b, F, K, N, L)
            if bmodel is None:
                continue
            btr, btime = _train_torch(bmodel, train_loader, val_loader, cfg, device, epochs, f"baseline_{b}")
            t0 = time.time(); bp, _ = _predict_torch(btr, test_loader); itime = time.time() - t0
            predictions[_DISPLAY[b]] = bp
            timing[_DISPLAY[b]] = {"train_time_s": round(btime, 2), "inference_time_s": round(itime, 3)}
            model_info[_DISPLAY[b]] = {"parameters": int(sum(p.numel() for p in bmodel.parameters())),
                                       "complexity": "O(L^2)" if b in ("transformer",) else "O(L)"}
        except Exception as e:
            logger.error(f"baseline {b} failed: {e}")

    # ---- tree baselines ----
    if do_trees:
        try:
            from models.baselines.lgbm import LGBMBaseline, LGBM_AVAILABLE
            from models.baselines.xgboost import XGBoostBaseline, XGB_AVAILABLE
            Xtr, Ytr = _collect_tree_arrays(train_loader)
            Xva, Yva = _collect_tree_arrays(val_loader)
            Xte, _ = _collect_tree_arrays(test_loader)
            # Pass None when val split is empty so tree models skip eval-set early stopping
            tree_val = (Xva, Yva) if Xva.shape[0] > 0 else (None, None)
            n_samp = y_true.shape[0]
            # Use fewer estimators in fast mode — no val set means no early stopping
            tree_n_est = 50 if fast else 500
            if LGBM_AVAILABLE:
                lg = LGBMBaseline(num_stocks=N, num_horizons=K, n_estimators=tree_n_est)
                lg.fit(Xtr, Ytr, *tree_val)
                predictions["LightGBM"] = lg.predict(Xte).reshape(n_samp, N, K)
                model_info["LightGBM"] = {"parameters": "n/a (GBDT)", "complexity": "O(trees)"}
            if XGB_AVAILABLE:
                xg = XGBoostBaseline(num_stocks=N, num_horizons=K, n_estimators=tree_n_est)
                xg.fit(Xtr, Ytr, *tree_val)
                predictions["XGBoost"] = xg.predict(Xte).reshape(n_samp, N, K)
                model_info["XGBoost"] = {"parameters": "n/a (GBDT)", "complexity": "O(trees)"}
        except Exception as e:
            logger.error(f"tree baselines failed: {e}")

    # ---- ARIMA ----
    if do_arima:
        try:
            import warnings as _w
            from models.baselines.arima import ARIMABaseline, STATSMODELS_AVAILABLE
            if STATSMODELS_AVAILABLE:
                ar = ARIMABaseline(num_stocks=N, num_horizons=K, horizons=horizons)
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    ar.fit(close_all[:n_train])
                test_close_full = close_all[n_train + n_val:]
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    ar_full = ar.predict(test_close_full)            # (T_test, N, K)
                anchor_idx = np.arange(y_true.shape[0]) + L - 1
                anchor_idx = anchor_idx[anchor_idx < ar_full.shape[0]]
                ar_pred = np.zeros_like(y_pred)
                ar_pred[:len(anchor_idx)] = ar_full[anchor_idx]
                predictions["ARIMA"] = ar_pred
                model_info["ARIMA"] = {"parameters": "n/a", "complexity": "O(p+q)"}
        except Exception as e:
            logger.error(f"ARIMA failed: {e}")

    # ---- ablations ----
    logger.info("=== Ablation variants ===")
    abl_epochs = 1 if fast else max(1, epochs // 2)
    ablation: Dict[str, Dict[str, float]] = {}
    abl_specs = {"Full": {}, "w/o WGMSP": {"use_wgmsp": False},
                 "w/o DARE": {"use_dare": False}, "w/o Mamba": {"use_mamba": False}}
    for vname, overrides in abl_specs.items():
        try:
            acfg = json.loads(json.dumps(cfg))
            acfg.setdefault("model", {}).update(overrides)
            am = build_model(acfg)
            safe_tag = "abl_" + vname.replace("/", "").replace(" ", "_")
            atr, _ = _train_torch(am, train_loader, val_loader, acfg, device, abl_epochs, safe_tag)
            ap, _ = _predict_torch(atr, test_loader)
            res = evaluate_all_metrics(ap, y_true, horizons, names)
            acc: Dict[str, List[float]] = {}
            for nm in names:
                for k, v in res[nm].get(horizons[0], {}).items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        acc.setdefault(k, []).append(v)
            ablation[vname] = {k: float(np.mean(vs)) for k, vs in acc.items()}
        except Exception as e:
            logger.error(f"ablation {vname} failed: {e}")

    # ---- evaluation ----
    logger.info("=== Evaluation & statistical tests ===")
    metrics_nested = {m: evaluate_all_metrics(predictions[m], y_true, horizons, names) for m in predictions}
    model_summary = _aggregate_summary(metrics_nested, names)
    proposed_by_h = _proposed_by_horizon(y_true, y_pred, horizons, names)
    stat_results = run_all_statistical_tests(
        {("proposed" if m == PROPOSED_KEY else m): predictions[m] for m in predictions},
        y_true, [("proposed" if m == PROPOSED_KEY else m) for m in predictions],
        horizons, names,
    )
    # relabel 'proposed' key for the significance table
    stat_results_disp = {}
    for hk, hv in stat_results.items():
        hv2 = dict(hv)
        if "dm_pvalues" in hv2 and hasattr(hv2["dm_pvalues"], "rename"):
            hv2["dm_pvalues"] = hv2["dm_pvalues"].rename(index={"proposed": PROPOSED_KEY},
                                                         columns={"proposed": PROPOSED_KEY})
        stat_results_disp[hk] = hv2

    # ---- trading / risk (proposed, h=1, equal-weight long signal) ----
    pr = y_pred[:, :, 0]; tr_ret = y_true[:, :, 0]
    # actual realised simple return ~ exp(logret)-1
    realised = np.expm1(tr_ret)
    signal = (pr > 0).astype(float)
    strat = np.nanmean(signal * realised, axis=1)            # daily portfolio return
    bench = np.nanmean(realised, axis=1)                     # buy & hold equal weight
    trading = {
        "annualized_return": annualized_return(strat),
        "sharpe_ratio": sharpe_ratio(strat),
        "max_drawdown": max_drawdown(strat),
        "calmar_ratio": calmar_ratio(strat),
        "hit_rate": float(np.mean((signal * realised) > 0)),
        "n_days": int(len(strat)),
    }
    risk_adjusted = {
        "sharpe_ratio": sharpe_ratio(strat),
        "sortino_ratio": float(np.sqrt(252) * np.mean(strat) / ((np.std(strat[strat < 0]) if (strat < 0).any() else 0.0) + 1e-9)),
        "calmar_ratio": calmar_ratio(strat),
        "annualized_volatility": float(np.std(strat) * np.sqrt(252)),
        "benchmark_sharpe": sharpe_ratio(bench),
    }

    # ---- regime + robustness ----
    regime_metrics = _regime_table(y_true, y_pred, anchor_close)
    robustness = _robustness(y_true, y_pred, anchor_close)

    # ---- price space for per-company figures ----
    y_pred_price = anchor_close[:, :, None] * np.exp(y_pred)
    y_true_price = anchor_close[:, :, None] * np.exp(y_true)

    # ---- persist raw arrays ----
    arr_dir = output_dir / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)
    np.save(arr_dir / "y_true.npy", y_true)
    np.save(arr_dir / "y_pred_proposed.npy", y_pred)
    for m, p in predictions.items():
        np.save(arr_dir / f"y_pred_{m.replace('/', '_').replace(' ', '_')}.npy", p)
    with open(output_dir / "model_summary.json", "w") as f:
        json.dump({m: {k: float(v) for k, v in d.items()} for m, d in model_summary.items()}, f, indent=2)

    # ---- bundle ----
    bundle = {
        "cfg": cfg, "stock_names": names, "feature_names": FEATURE_COLUMNS, "horizons": horizons,
        "close_all": close_all, "volume_all": volume_all, "dates_all": dates_all,
        "features_TNF": np.stack([df[FEATURE_COLUMNS].values for df in feature_dfs], axis=1)[n_train + n_val:],
        "y_true": y_true, "y_pred": y_pred,
        "y_true_price": y_true_price, "y_pred_price": y_pred_price,
        "test_dates": test_dates, "close_test": anchor_close,
        "adjacency": adjacency, "embeddings": emb, "embedding_labels": emb_lab,
        "feature_importance": feature_importance,
        "model_summary": model_summary, "metrics_nested": metrics_nested,
        "proposed_metrics_by_h": proposed_by_h, "proposed_key": PROPOSED_KEY,
        "ablation": ablation, "stat_results": stat_results_disp,
        "trading": trading, "risk_adjusted": risk_adjusted,
        "strategy_returns": strat, "benchmark_returns": bench,
        "regime_metrics": regime_metrics, "robustness": robustness,
        "training_history": history, "model_info": model_info, "timing": timing,
    }

    # ---- figures + tables ----
    from visualization.figures import generate_all_figures
    from visualization.tables_paper import generate_all_tables
    n_fig = generate_all_figures(bundle, str(fig_dir))
    n_tab = generate_all_tables(bundle, str(tab_dir))

    logger.info(f"PAPER PIPELINE COMPLETE — {n_fig} figures, {n_tab} tables, {len(predictions)} models.")
    return {"n_figures": n_fig, "n_tables": n_tab, "models": list(predictions.keys())}


def _regime_table(y_true, y_pred, close_test):
    ret = np.diff(np.log(close_test).mean(axis=1), prepend=np.log(close_test[0]).mean())
    w = min(21, len(ret))
    roll = np.convolve(ret, np.ones(w) / w, mode="same")
    lo, hi = np.percentile(roll, [33, 66])
    regimes = {"Bull": roll > hi, "Bear": roll < lo, "Sideways": (roll >= lo) & (roll <= hi)}
    out = {}
    for reg, mask in regimes.items():
        if mask.sum() < 3:
            continue
        t = y_true[mask, :, 0]; p = y_pred[mask, :, 0]; m = np.isfinite(t) & np.isfinite(p)
        out[reg] = {
            "n_days": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean((t[m] - p[m]) ** 2))),
            "mae": float(np.mean(np.abs(t[m] - p[m]))),
            "directional_accuracy": float(np.mean(np.sign(t[m]) == np.sign(p[m]))),
        }
    return out


def _robustness(y_true, y_pred, close_test):
    ret = np.diff(np.log(close_test).mean(axis=1), prepend=np.log(close_test[0]).mean())
    w = min(21, len(ret))
    vol = np.convolve(np.abs(ret), np.ones(w) / w, mode="same")
    hi = np.percentile(vol, 75)
    mask = vol > hi
    res = {}
    for label, mm in [("high_volatility", mask), ("normal", ~mask)]:
        if mm.sum() < 3:
            continue
        t = y_true[mm, :, 0]; p = y_pred[mm, :, 0]; g = np.isfinite(t) & np.isfinite(p)
        res[f"rmse_{label}"] = float(np.sqrt(np.mean((t[g] - p[g]) ** 2)))
        res[f"da_{label}"] = float(np.mean(np.sign(t[g]) == np.sign(p[g])))
    return res
