"""main.py — MS-DGSTMamba-XAI Master Orchestrator."""
from __future__ import annotations

# Suppress noisy third-party warnings before any other import.
import warnings
warnings.filterwarnings("ignore")
try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=HessianInversionWarning)
except Exception:
    pass

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from loguru import logger

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.seed import set_seed
from utils.logging_utils import setup_logger
from utils.preprocessing import parse_nasdaq_csv, align_stocks, create_rolling_folds
from utils.feature_engineering import (
    compute_all_features, compute_index_returns, fit_hmm_regime, FEATURE_COLUMNS,
)
from utils.data_loader import build_dataloaders, MultiStockScaler
from utils.device import resolve_device_from_cfg


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Mode: preprocess
# ---------------------------------------------------------------------------

def run_preprocess(cfg: Dict[str, Any]):
    """Parse raw CSVs → compute features → align → save processed."""
    data_cfg = cfg["data"]
    data_dir = Path(data_cfg["data_dir"])
    out_dir = Path(data_cfg.get("processed_dir", "processed_data"))
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(data_dir.glob("*.csv"))[: data_cfg.get("num_stocks", 10)]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    # Pass 1: load raw OHLCV
    raw_dfs: Dict[str, Any] = {}
    for f in csv_files:
        raw_dfs[f.stem] = parse_nasdaq_csv(str(f))

    # Align raw frames
    aligned_raw, stock_names = align_stocks(list(raw_dfs.values()), list(raw_dfs.keys()))
    aligned_raw_dict = dict(zip(stock_names, aligned_raw))

    # Compute index returns + HMM
    index_returns = compute_index_returns(aligned_raw_dict)
    n_total = len(index_returns)
    train_end = int(n_total * data_cfg.get("train_ratio", 0.70))
    hmm_model, high_vol_state = fit_hmm_regime(index_returns.iloc[:train_end])

    # Pass 2: compute features with full cross-stock context
    feature_dfs = []
    for name, df in zip(stock_names, aligned_raw):
        feat_df = compute_all_features(
            df,
            all_dfs=aligned_raw_dict,
            ticker=name,
            hmm_model=hmm_model,
            high_vol_state=high_vol_state,
            index_returns=index_returns,
        )
        feat_df.to_parquet(out_dir / f"{name}_features.parquet")
        feature_dfs.append(feat_df)

    logger.info(f"Processed {len(feature_dfs)} stocks → {out_dir}")

    with open(out_dir / "stock_names.json", "w") as f:
        json.dump(stock_names, f)

    logger.info("Preprocessing complete.")
    return feature_dfs, stock_names


# ---------------------------------------------------------------------------
# Mode: train
# ---------------------------------------------------------------------------

def run_train(cfg: Dict[str, Any], output_dir: Path, baseline: Optional[str] = None) -> None:
    from training.train import train_novel, train_baseline
    if baseline is None:
        train_novel(cfg, output_dir)
    else:
        train_baseline(cfg, baseline, output_dir)


# ---------------------------------------------------------------------------
# Mode: evaluate
# ---------------------------------------------------------------------------

def run_evaluate(
    cfg: Dict[str, Any],
    model_path: str,
    output_dir: Path,
    stock_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from evaluation.evaluate import run_full_evaluation

    data_cfg = cfg["data"]
    device = resolve_device_from_cfg(cfg)

    processed_dir = Path(data_cfg.get("processed_dir", "processed_data"))
    feature_dfs, names = _load_processed(cfg, processed_dir)
    if stock_names is None:
        stock_names = names

    scaler = MultiStockScaler()
    _, _, test_loader = build_dataloaders(
        feature_dfs,
        scaler=scaler,
        lookback=data_cfg.get("lookback", 60),
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.10),
        batch_size=cfg["training"].get("batch_size", 16),
    )

    from models.novel_architecture import build_model
    model = build_model(cfg)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model = model.to(device)

    from training.trainer import Trainer
    from training.losses import build_criterion
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        scheduler=None,
        loss_fn=build_criterion(cfg),
        device=device,
        cfg=cfg,
    )

    preds, targets, _ = trainer.predict(test_loader)

    results = run_full_evaluation(
        predictions={"proposed": preds},
        targets=targets,
        model_names=["proposed"],
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
        stock_names=stock_names,
        output_dir=str(output_dir),
    )

    np.save(output_dir / "y_pred.npy", preds)
    np.save(output_dir / "y_true.npy", targets)

    return results


# ---------------------------------------------------------------------------
# Mode: explain
# ---------------------------------------------------------------------------

def run_explain(
    cfg: Dict[str, Any],
    model_path: str,
    output_dir: Path,
    stock_names: Optional[List[str]] = None,
) -> None:
    from explainability.explain import run_all_explanations

    data_cfg = cfg["data"]
    device = resolve_device_from_cfg(cfg)

    processed_dir = Path(data_cfg.get("processed_dir", "processed_data"))
    feature_dfs, names = _load_processed(cfg, processed_dir)
    if stock_names is None:
        stock_names = names

    scaler = MultiStockScaler()
    _, _, test_loader = build_dataloaders(
        feature_dfs,
        scaler=scaler,
        lookback=data_cfg.get("lookback", 60),
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.10),
        batch_size=cfg["training"].get("batch_size", 16),
    )

    from models.novel_architecture import build_model
    model = build_model(cfg)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model = model.to(device)

    run_all_explanations(
        model=model,
        test_loader=test_loader,
        feature_names=FEATURE_COLUMNS,
        stock_names=stock_names,
        device=device,
        output_dir=str(output_dir / "explanations"),
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
    )


# ---------------------------------------------------------------------------
# Mode: visualize
# ---------------------------------------------------------------------------

def run_visualize(
    cfg: Dict[str, Any],
    eval_output_dir: Path,
    figures_dir: Path,
    stock_names: Optional[List[str]] = None,
) -> None:
    from visualization.plots import plot_all
    from visualization.tables import make_main_results_table, make_per_stock_table, make_dm_test_table

    figures_dir.mkdir(parents=True, exist_ok=True)

    results_path = eval_output_dir / "tables" / "full_results.json"
    if not results_path.exists():
        logger.warning(f"Evaluation results not found at {results_path}. Skipping visualisation.")
        return

    with open(results_path) as f:
        full_results = json.load(f)

    y_true = np.load(eval_output_dir / "y_true.npy") if (eval_output_dir / "y_true.npy").exists() else None
    y_pred = np.load(eval_output_dir / "y_pred.npy") if (eval_output_dir / "y_pred.npy").exists() else None

    if y_true is not None and y_pred is not None:
        _names = stock_names or [f"Stock{i}" for i in range(y_true.shape[1])]
        plot_all(
            y_true=y_true,
            y_pred=y_pred,
            shap_results=None,
            ig_results=None,
            attention_matrix=None,
            stock_names=_names,
            feature_names=FEATURE_COLUMNS,
            training_history=full_results.get("training_history"),
            model_comparison_results=full_results.get("metrics"),
            output_dir=str(figures_dir),
            horizons=[f"h={h}" for h in cfg["data"].get("horizons", [1, 5, 10, 21])],
        )

    logger.info(f"Visualisation complete. Figures in {figures_dir}")


# ---------------------------------------------------------------------------
# Mode: benchmark
# ---------------------------------------------------------------------------

def run_benchmark(cfg: Dict[str, Any], output_dir: Path) -> None:
    baselines = [
        "lstm", "gru", "bilstm", "transformer",
        "informer", "tft", "nhits", "lgbm", "xgboost",
    ]
    for b in baselines:
        logger.info(f"=== Benchmarking baseline: {b} ===")
        try:
            run_train(cfg, output_dir / "baselines" / b, baseline=b)
        except Exception as e:
            logger.error(f"Baseline {b} training failed: {e}")


# ---------------------------------------------------------------------------
# Mode: test
# ---------------------------------------------------------------------------

def run_tests() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=str(ROOT),
    )
    return result.returncode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_processed(cfg, processed_dir: Path):
    names_path = processed_dir / "stock_names.json"
    if names_path.exists():
        with open(names_path) as f:
            names = json.load(f)
        import pandas as pd
        feature_dfs = []
        for n in names:
            p = processed_dir / f"{n}_features.parquet"
            if p.exists():
                feature_dfs.append(pd.read_parquet(str(p)))
        if feature_dfs:
            return feature_dfs, names
    logger.info("Processed data not found — running preprocessing...")
    return run_preprocess(cfg)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MS-DGSTMamba-XAI Orchestrator")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["preprocess", "train", "evaluate", "explain", "visualize", "all", "benchmark", "test", "paper"],
        default="paper",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--device", type=str, default=None,
                        help="Optional device override: cpu, cuda, cuda:0, etc.")
    parser.add_argument("--fast", action="store_true",
                        help="Smoke run: few epochs and a baseline/ablation subset (for verification).")
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    setup_logger(str(out_root / "main.log"))

    if args.mode == "test":
        sys.exit(run_tests())

    cfg = load_config(args.config)
    if args.device:
        cfg.setdefault("training", {})["device"] = args.device

    # --- GPU sanity check ---------------------------------------------------
    _requested_device = cfg.get("training", {}).get("device", "auto")
    if not torch.cuda.is_available():
        if str(_requested_device).startswith("cuda"):
            logger.error(
                "CUDA device requested but torch.cuda.is_available() is False. "
                "Check that: (1) the CUDA wheel of PyTorch was installed "
                "(re-run setup_env.sh without arguments to use the cu124 default), "
                "(2) your NVIDIA driver is installed (run: nvidia-smi), "
                "(3) you are not inside a CPU-only container."
            )
        else:
            logger.warning(
                "No CUDA GPU detected — running on CPU. "
                "If you have an NVIDIA GPU, reinstall PyTorch with CUDA support: "
                "re-run ./setup_env.sh (defaults to cu124 for RTX 30xx/40xx)."
            )
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        logger.info(f"CUDA available: {gpu_name} ({vram_gb:.1f} GB VRAM) — using GPU.")
    # ------------------------------------------------------------------------

    set_seed(cfg["training"].get("seed", 42))

    train_dir = out_root / "training"
    eval_dir = out_root / "evaluation"
    fig_dir = out_root / "figures"

    model_path = args.model_path or str(train_dir / "best_model_best.pt")

    if args.mode == "preprocess":
        run_preprocess(cfg)

    elif args.mode == "train":
        train_dir.mkdir(parents=True, exist_ok=True)
        run_train(cfg, train_dir, baseline=args.baseline)

    elif args.mode == "evaluate":
        eval_dir.mkdir(parents=True, exist_ok=True)
        run_evaluate(cfg, model_path, eval_dir)

    elif args.mode == "explain":
        run_explain(cfg, model_path, out_root)

    elif args.mode == "visualize":
        run_visualize(cfg, eval_dir, fig_dir)

    elif args.mode == "benchmark":
        run_benchmark(cfg, out_root)

    elif args.mode == "paper":
        from pipeline import run_paper
        logger.info("===== PAPER PIPELINE (proposed + baselines + ablations + figures + tables) =====")
        run_paper(cfg, out_root, fast=args.fast)

    elif args.mode == "all":
        logger.info("===== FULL PIPELINE (delegates to the verified 'paper' pipeline) =====")
        from pipeline import run_paper
        run_paper(cfg, out_root, fast=args.fast)
        logger.info("===== PIPELINE COMPLETE =====")


if __name__ == "__main__":
    main()
