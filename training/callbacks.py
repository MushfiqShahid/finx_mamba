"""training/callbacks.py — EarlyStopping and ModelCheckpoint callbacks."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from loguru import logger


class EarlyStopping:
    """Early stopping with best weight restoration.

    Args:
        patience: Epochs to wait without improvement.
        min_delta: Minimum improvement to count as improvement.
        mode: 'min' (lower is better) or 'max'.
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-5,
        mode: str = "min",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value: Optional[float] = None
        self.should_stop = False
        self.best_state: Optional[dict] = None

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def __call__(self, value: float, model: torch.nn.Module) -> bool:
        """Check whether to stop.

        Args:
            value: Current metric value.
            model: Model whose weights to save if improved.

        Returns:
            True if training should stop.
        """
        if self._is_improvement(value):
            self.best_value = value
            self.counter = 0
            # Deep copy state dict
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            logger.debug(f"EarlyStopping: new best = {value:.6f}")
        else:
            self.counter += 1
            logger.debug(
                f"EarlyStopping: no improvement ({self.counter}/{self.patience}), "
                f"best={self.best_value:.6f}"
            )
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(f"EarlyStopping triggered after {self.patience} epochs without improvement.")

        return self.should_stop

    def restore_best_weights(self, model: torch.nn.Module) -> None:
        """Restore model weights to the best observed checkpoint."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            logger.info(f"Restored best model weights (best value: {self.best_value:.6f})")
        else:
            logger.warning("No best state saved; weights not restored.")


class ModelCheckpoint:
    """Save model checkpoint when metric improves.

    Args:
        checkpoint_dir: Directory to save checkpoints.
        model_name: Prefix for checkpoint file names.
        mode: 'min' or 'max'.
        save_last: Whether to also save the last checkpoint.
    """

    def __init__(
        self,
        checkpoint_dir: str = "results/checkpoints",
        model_name: str = "model",
        mode: str = "min",
        save_last: bool = True,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.mode = mode
        self.save_last = save_last
        self.best_value: Optional[float] = None
        self.best_path: Optional[Path] = None

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < self.best_value
        return value > self.best_value

    def __call__(
        self,
        value: float,
        model: torch.nn.Module,
        optimizer: Any = None,
        epoch: int = 0,
        extra: Optional[dict] = None,
    ) -> Optional[Path]:
        """Save checkpoint if improved.

        Returns:
            Path to saved checkpoint, or None if not improved.
        """
        save_path = None

        if self._is_improvement(value):
            self.best_value = value
            path = self.checkpoint_dir / f"{self.model_name}_best.pt"
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metric_value": value,
            }
            if optimizer is not None:
                state["optimizer_state_dict"] = optimizer.state_dict()
            if extra:
                state.update(extra)
            torch.save(state, path)
            self.best_path = path
            save_path = path
            logger.info(f"Checkpoint saved: {path} (value={value:.6f})")

        if self.save_last:
            last_path = self.checkpoint_dir / f"{self.model_name}_last.pt"
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metric_value": value,
            }
            if optimizer is not None:
                state["optimizer_state_dict"] = optimizer.state_dict()
            torch.save(state, last_path)

        return save_path

    def load_best(self, model: torch.nn.Module, device: Optional[torch.device] = None) -> dict:
        """Load best checkpoint into model."""
        if self.best_path is None or not self.best_path.exists():
            raise FileNotFoundError(f"Best checkpoint not found: {self.best_path}")
        map_location = device or "cpu"
        state = torch.load(self.best_path, map_location=map_location)
        model.load_state_dict(state["model_state_dict"])
        logger.info(f"Loaded best checkpoint from {self.best_path}")
        return state
