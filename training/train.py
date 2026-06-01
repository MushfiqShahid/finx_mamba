"""training/train.py — Training entry point for MS-DGSTMamba-XAI."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml
from loguru import logger

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from utils.seed import set_seed
from utils.logging_utils import setup_logger
from utils.preprocessing import parse_nasdaq_csv, align_stocks, create_rolling_folds
from utils.feature_engineering import compute_all_features, compute_index_returns, FEATURE_COLUMNS
from utils.data_loader import build_dataloaders, MultiStockScaler
from utils.device import resolve_device_from_cfg
from models.novel_architecture import build_model
from training.trainer import Trainer, build_optimizer, build_scheduler
from training.losses import CompoundLoss, build_criterion
from training.callbacks import EarlyStopping, ModelCheckpoint


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _load_and_preprocess(cfg: Dict[str, Any]):
    """Shared data loading + feature engineering for novel and baseline trainers."""
    data_cfg = cfg["data"]
    data_dir = Path(data_cfg["data_dir"])
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    # FIX: original code called compute_all_features(df) with no all_dfs arg.
    # Two-pass approach: first load raw DFs, then compute cross-stock features together.
    raw_dfs: Dict[str, Any] = {}
    names = []
    for f in csv_files[: data_cfg.get("num_stocks", 10)]:
        df = parse_nasdaq_csv(str(f))
        raw_dfs[f.stem] = df
        names.append(f.stem)

    logger.info(f"Loaded raw CSVs for {len(names)} stocks: {names}")

    # Align raw OHLCV first
    aligned_raw, stock_names = align_stocks(list(raw_dfs.values()), list(raw_dfs.keys()))
    aligned_raw_dict = dict(zip(stock_names, aligned_raw))

    # Compute equal-weighted index returns for HMM
    index_returns = compute_index_returns(aligned_raw_dict)

    # Fit HMM on training portion of index returns
    from utils.feature_engineering import fit_hmm_regime
    n_total = len(index_returns)
    train_end = int(n_total * data_cfg.get("train_ratio", 0.70))
    hmm_model, high_vol_state = fit_hmm_regime(
        index_returns.iloc[:train_end],
        n_components=cfg.get("features", {}).get("hmm", {}).get("n_components", 3),
    )

    # Compute all features with cross-stock context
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
        feature_dfs.append(feat_df)

    logger.info(f"Features computed for {len(feature_dfs)} stocks")
    return feature_dfs, stock_names


def train_novel(cfg: Dict[str, Any], output_dir: Path) -> None:
    """Train the MS-DGSTMamba-XAI model."""
    set_seed(cfg["training"].get("seed", 42))
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    feature_dfs, stock_names = _load_and_preprocess(cfg)

    scaler = MultiStockScaler()
    train_loader, val_loader, _ = build_dataloaders(
        feature_dfs,
        scaler=scaler,
        lookback=data_cfg.get("lookback", 60),
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.10),
        batch_size=train_cfg.get("batch_size", 16),
        num_workers=train_cfg.get("num_workers", 2),
        pin_memory=train_cfg.get("pin_memory", True),
    )

    scaler_path = output_dir / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"Scaler saved to {scaler_path}")

    model = build_model(cfg)
    device = resolve_device_from_cfg(cfg)
    model = model.to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    loss_fn = build_criterion(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    es_cfg = train_cfg.get("early_stopping", {})
    callbacks = [
        EarlyStopping(
            patience=es_cfg.get("patience", 15),
            min_delta=es_cfg.get("min_delta", 1e-5),
            mode=es_cfg.get("mode", "min"),
        ),
        ModelCheckpoint(str(output_dir), model_name="best_model"),
    ]

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        cfg=cfg,
        callbacks=callbacks,
    )

    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=train_cfg.get("max_epochs", 150),
    )

    logger.info(f"Training complete. Best model in {output_dir}")


def train_baseline(cfg: Dict[str, Any], model_name: str, output_dir: Path) -> None:
    """Train a single baseline model."""
    set_seed(cfg["training"].get("seed", 42))
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    feature_dfs, _ = _load_and_preprocess(cfg)

    scaler = MultiStockScaler()
    train_loader, val_loader, _ = build_dataloaders(
        feature_dfs,
        scaler=scaler,
        lookback=data_cfg.get("lookback", 60),
        horizons=data_cfg.get("horizons", [1, 5, 10, 21]),
        train_ratio=data_cfg.get("train_ratio", 0.70),
        val_ratio=data_cfg.get("val_ratio", 0.10),
        batch_size=train_cfg.get("batch_size", 16),
        num_workers=train_cfg.get("num_workers", 2),
    )

    device = resolve_device_from_cfg(cfg)

    num_features = data_cfg.get("num_features", 67)
    num_horizons = len(data_cfg.get("horizons", [1, 5, 10, 21]))
    num_stocks = data_cfg.get("num_stocks", 10)
    lookback = data_cfg.get("lookback", 60)

    model_name_lower = model_name.lower()

    if model_name_lower == "lstm":
        from models.baselines.lstm import LSTMBaseline
        model = LSTMBaseline(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "gru":
        from models.baselines.gru import GRUBaseline
        model = GRUBaseline(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "bilstm":
        from models.baselines.bilstm import BiLSTMBaseline
        model = BiLSTMBaseline(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "transformer":
        from models.baselines.transformer import VanillaTransformer
        model = VanillaTransformer(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "informer":
        from models.baselines.informer import InformerBaseline
        model = InformerBaseline(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "tft":
        from models.baselines.tft import TFTBaseline
        model = TFTBaseline(num_features=num_features, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower == "nhits":
        from models.baselines.nhits import NHiTSBaseline
        model = NHiTSBaseline(num_features=num_features, lookback=lookback, num_horizons=num_horizons, num_stocks=num_stocks)
    elif model_name_lower in ("lgbm", "lightgbm"):
        from models.baselines.lgbm import LGBMBaseline
        _train_tree_baseline(LGBMBaseline, train_loader, val_loader, output_dir, model_name_lower)
        return
    elif model_name_lower in ("xgboost", "xgb"):
        from models.baselines.xgboost import XGBoostBaseline
        _train_tree_baseline(XGBoostBaseline, train_loader, val_loader, output_dir, model_name_lower)
        return
    elif model_name_lower == "arima":
        logger.warning("ARIMA training handled separately via arima.fit(close_prices).")
        return
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    model = model.to(device)
    loss_fn = build_criterion(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    es_cfg = train_cfg.get("early_stopping", {})
    callbacks = [
        EarlyStopping(patience=es_cfg.get("patience", 15), mode=es_cfg.get("mode", "min")),
        ModelCheckpoint(str(output_dir), model_name=f"best_{model_name_lower}"),
    ]

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        cfg=cfg,
        callbacks=callbacks,
    )

    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=train_cfg.get("max_epochs", 150),
    )
    logger.info(f"Baseline {model_name} training complete.")


def _train_tree_baseline(cls, train_loader, val_loader, output_dir: Path, name: str) -> None:
    import numpy as np

    X_train, y_train = [], []
    for batch in train_loader:
        # FIX: batch is (x_tensor, y_tensor, dates) not a dict
        x_b, y_b, _ = batch
        X_train.append(x_b.numpy())
        y_train.append(y_b.numpy())

    X_val, y_val = [], []
    for batch in val_loader:
        x_b, y_b, _ = batch
        X_val.append(x_b.numpy())
        y_val.append(y_b.numpy())

    X_train = np.concatenate(X_train, axis=0)   # (B, N, L, F)
    y_train = np.concatenate(y_train, axis=0)
    X_val = np.concatenate(X_val, axis=0)
    y_val = np.concatenate(y_val, axis=0)

    # Use last timestep: (B, N, L, F) → (B*N, F)
    B, N, L, F = X_train.shape
    X_train_last = X_train[:, :, -1, :].reshape(B * N, F)
    y_train_flat = y_train.reshape(B * N, -1)

    Bv, Nv, Lv, Fv = X_val.shape
    X_val_last = X_val[:, :, -1, :].reshape(Bv * Nv, Fv)
    y_val_flat = y_val.reshape(Bv * Nv, -1)

    model = cls()
    model.fit(X_train_last, y_train_flat, X_val_last, y_val_flat)
    save_path = str(output_dir / f"best_{name}.pkl")
    model.save(save_path)
    logger.info(f"Tree baseline {name} saved to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="MS-DGSTMamba-XAI Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--mode", type=str, choices=["novel", "baseline"], default="novel")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/training")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(str(output_dir / "train.log"))

    if args.mode == "novel":
        train_novel(cfg, output_dir)
    elif args.mode == "baseline":
        if args.model is None:
            raise ValueError("--model must be specified for baseline mode.")
        train_baseline(cfg, args.model, output_dir)
