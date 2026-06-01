from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Resolve a torch device string with runtime CUDA availability checks."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device_str = str(device).lower()
    if device_str == "gpu":
        device_str = "cuda"

    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(device_str)

    return torch.device("cpu")


def resolve_device_from_cfg(cfg: Dict[str, Any], override: Optional[str] = None) -> torch.device:
    train_cfg = cfg.get("training", {}) if isinstance(cfg, dict) else {}
    if override is not None:
        return resolve_device(override)
    return resolve_device(train_cfg.get("device", "cuda"))
