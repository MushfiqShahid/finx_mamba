"""training/trainer.py — Trainer class for MS-DGSTMamba-XAI and baselines."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader

from training.callbacks import EarlyStopping, ModelCheckpoint
from training.losses import CompoundLoss


class Trainer:
    """Training, validation and test loop with curriculum learning,
    mixed precision, gradient clipping, and early stopping.

    FIX: __init__ signature was (model, criterion, optimizer, scheduler, config, device, ...)
    but train.py called it as Trainer(model=, optimizer=, scheduler=, loss_fn=, device=, cfg=, callbacks=).
    Unified to accept both keyword patterns.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        # FIX: accept either loss_fn= or criterion=
        loss_fn: Optional[CompoundLoss] = None,
        criterion: Optional[CompoundLoss] = None,
        # FIX: accept either cfg= or config=
        cfg: Optional[dict] = None,
        config: Optional[dict] = None,
        device: Optional[torch.device] = None,
        # FIX: callbacks list from train.py was ignored; now properly handled
        callbacks: Optional[list] = None,
        checkpoint_name: str = "proposed",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Resolve loss_fn / criterion alias
        self.criterion = loss_fn if loss_fn is not None else criterion
        if self.criterion is None:
            raise ValueError("Either loss_fn or criterion must be provided.")

        # Resolve cfg / config alias
        self.config = cfg if cfg is not None else config
        if self.config is None:
            self.config = {}

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_cfg = self.config.get("training", {})
        self.max_epochs = train_cfg.get("max_epochs", 150)
        self.grad_clip = train_cfg.get("gradient_clip", 1.0)
        self.grad_accum = train_cfg.get("gradient_accumulation_steps", 1)

        # Mixed precision
        mp_cfg = train_cfg.get("mixed_precision", {})
        self.use_amp = mp_cfg.get("enabled", True) and torch.cuda.is_available()
        amp_dtype_str = mp_cfg.get("dtype", "float16")
        self.amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
        # FIX: GradScaler only needed for fp16, not bfloat16
        self.grad_scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        # Build early stopping and checkpoint from callbacks or config
        self._early_stopping: Optional[EarlyStopping] = None
        self._checkpoint: Optional[ModelCheckpoint] = None

        if callbacks:
            for cb in callbacks:
                if isinstance(cb, EarlyStopping):
                    self._early_stopping = cb
                elif isinstance(cb, ModelCheckpoint):
                    self._checkpoint = cb

        # Fallback: build from config if not provided via callbacks
        if self._early_stopping is None:
            es_cfg = train_cfg.get("early_stopping", {})
            self._early_stopping = EarlyStopping(
                patience=es_cfg.get("patience", 15),
                min_delta=es_cfg.get("min_delta", 1e-5),
                mode=es_cfg.get("mode", "min"),
            )

        if self._checkpoint is None:
            ckpt_dir = self.config.get("paths", {}).get("checkpoints_dir", "results/checkpoints")
            es_cfg = train_cfg.get("early_stopping", {})
            self._checkpoint = ModelCheckpoint(
                checkpoint_dir=ckpt_dir,
                model_name=checkpoint_name,
                mode=es_cfg.get("mode", "min"),
            )

        # Curriculum learning
        self.curriculum_cfg = train_cfg.get("curriculum", {})
        self.all_horizons = self.config.get("sequence", {}).get("horizons", [1, 5, 10, 21])

        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "val_mae_h1": [],
        }

    def _get_active_horizons(self, epoch: int) -> Optional[List[int]]:
        if not self.curriculum_cfg.get("enabled", False):
            return None
        for schedule in self.curriculum_cfg.get("horizon_schedule", []):
            start, end = schedule["epochs"]
            if start <= epoch <= end:
                return schedule["active_horizons"]
        return None

    def _forward_step(self, batch: Tuple) -> Tuple:
        x, y, _ = batch
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)

        with torch.cuda.amp.autocast(
            enabled=self.use_amp,
            dtype=self.amp_dtype if self.use_amp else torch.float32,
        ):
            pred = self.model(x)
            loss_dict = self.criterion(pred, y)

        return loss_dict, pred.detach(), y

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        active = self._get_active_horizons(epoch)
        if active is not None:
            self.criterion.set_active_horizons(active)
        else:
            self.criterion.active_horizons = None

        self.optimizer.zero_grad()

        for step, batch in enumerate(loader):
            loss_dict, _, _ = self._forward_step(batch)
            loss = loss_dict["total"] / self.grad_accum

            if self.use_amp and self.amp_dtype == torch.float16:
                self.grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % self.grad_accum == 0:
                if self.use_amp and self.amp_dtype == torch.float16:
                    self.grad_scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += loss_dict["total"].item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_preds = []
        all_targets = []
        total_loss = 0.0
        n_batches = 0

        saved_horizons = self.criterion.active_horizons
        self.criterion.active_horizons = None

        for batch in loader:
            x, y, _ = batch
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(
                enabled=self.use_amp,
                dtype=self.amp_dtype if self.use_amp else torch.float32,
            ):
                pred = self.model(x)
                loss_dict = self.criterion(pred, y)

            total_loss += loss_dict["total"].item()
            n_batches += 1
            all_preds.append(pred.cpu().float().numpy())
            all_targets.append(y.cpu().float().numpy())

        self.criterion.active_horizons = saved_horizons

        if not all_preds:
            return {"val_loss": float("nan"), "val_mae_h1": float("nan")}

        preds_np = np.concatenate(all_preds, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        mae_h1 = np.mean(np.abs(preds_np[:, :, 0] - targets_np[:, :, 0]))

        return {
            "val_loss": total_loss / max(n_batches, 1),
            "val_mae_h1": float(mae_h1),
        }

    # FIX: train.py calls trainer.fit(train_loader=, val_loader=, max_epochs=)
    # but original Trainer.fit() only accepted (train_loader, val_loader) without max_epochs param.
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        if max_epochs is not None:
            self.max_epochs = max_epochs

        logger.info(f"Starting training for up to {self.max_epochs} epochs on {self.device}")

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_epoch(train_loader, epoch)
            val_metrics = self._validate_epoch(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            val_loss = val_metrics["val_loss"]
            val_mae = val_metrics["val_mae_h1"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mae_h1"].append(val_mae)

            # Fall back to train_loss when val is empty (e.g. small fast-mode split)
            callback_metric = val_mae if np.isfinite(val_mae) else train_loss

            self._checkpoint(callback_metric, self.model, self.optimizer, epoch)

            if self._early_stopping(callback_metric, self.model):
                logger.info(f"Early stopping at epoch {epoch}")
                self._early_stopping.restore_best_weights(self.model)
                break

            if epoch % 10 == 0 or epoch == 1:
                active = self._get_active_horizons(epoch)
                logger.info(
                    f"Epoch {epoch:4d}/{self.max_epochs} | "
                    f"train_loss={train_loss:.5f} | "
                    f"val_loss={val_loss:.5f} | "
                    f"val_mae_h1={val_mae:.5f} | "
                    f"lr={self.optimizer.param_groups[0]['lr']:.2e} | "
                    f"active_horizons={active}"
                )

        return self.history

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, list]:
        self.model.eval()
        all_preds, all_targets, all_dates = [], [], []

        for batch in loader:
            x, y, dates = batch
            x = x.to(self.device, non_blocking=True)
            with torch.cuda.amp.autocast(
                enabled=self.use_amp,
                dtype=self.amp_dtype if self.use_amp else torch.float32,
            ):
                pred = self.model(x)
            all_preds.append(pred.cpu().float().numpy())
            all_targets.append(y.float().numpy())
            all_dates.extend(dates)

        preds = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        return preds, targets, all_dates


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    opt_cfg = config.get("training", {}).get("optimizer", {})
    return torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 3e-4),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
        eps=opt_cfg.get("eps", 1e-8),
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    sched_cfg = config.get("training", {}).get("scheduler", {})
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=sched_cfg.get("T_0", 10),
        T_mult=sched_cfg.get("T_mult", 2),
        eta_min=sched_cfg.get("eta_min", 1e-6),
    )
