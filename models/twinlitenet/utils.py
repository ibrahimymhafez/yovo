"""Training utilities for TwinLiteNet: seeding, LR schedule, checkpointing, logging."""
import csv
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

UnionPath = str | Path


def set_seed(seed: int) -> None:
    """Seed Python, PyTorch (and NumPy if installed) for reproducible runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def get_device(device: Optional[str] = None) -> torch.device:
    """Resolve target torch device (defaults to CUDA when available)."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(model: nn.Module, config: Any) -> torch.optim.Adam:
    """Build Adam optimizer matching the official TwinLiteNet repo."""
    return torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )


def poly_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    init_lr: float,
    epoch: int,
    max_epochs: int,
    power: float = 0.9,
) -> float:
    """Polynomial learning-rate decay: lr = init_lr * (1 - epoch / max_epochs) ** power.

    Follows ``poly_lr_scheduler`` in github.com/chequanghuy/TwinLiteNet.
    """
    if max_epochs <= 0:
        raise ValueError(f"max_epochs must be positive, got {max_epochs}")
    progress = min(max(epoch, 0), max_epochs) / float(max_epochs)
    lr = init_lr * ((1.0 - progress) ** power)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def unpack_batch(
    batch: Any,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Normalize DataLoader batch formats into ``(images, (da_mask, ll_mask))``.

    Supports:
      - ``(images, (da_mask, ll_mask))``
      - ``(names, images, (da_mask, ll_mask))``  (``TwinLiteNetDataset`` format)
      - ``(images, da_mask, ll_mask)``
      - ``{"image": ..., "da": ..., "ll": ...}``
        (also accepts keys ``images`` / ``drivable_area`` / ``lane_line``)
    """
    if isinstance(batch, dict):
        images = batch.get("image", batch.get("images"))
        da_mask = batch.get("da", batch.get("drivable_area"))
        ll_mask = batch.get("ll", batch.get("lane_line"))
        if images is None or da_mask is None or ll_mask is None:
            raise ValueError(f"Unrecognized batch dict keys: {list(batch.keys())}")
        return images, (da_mask, ll_mask)

    if isinstance(batch, (list, tuple)):
        if len(batch) == 2 and isinstance(batch[1], (list, tuple)) and len(batch[1]) == 2:
            images, (da_mask, ll_mask) = batch
            return images, (da_mask, ll_mask)
        if len(batch) == 3 and isinstance(batch[2], (list, tuple)) and len(batch[2]) == 2:
            _, images, (da_mask, ll_mask) = batch
            return images, (da_mask, ll_mask)
        if len(batch) == 3:
            images, da_mask, ll_mask = batch
            return images, (da_mask, ll_mask)

    raise ValueError(
        "Unsupported batch format; expected (images, (da, ll)), (images, da, ll), "
        "or a dict with image/da/ll keys."
    )


def save_checkpoint(
    path: UnionPath,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    best_score: float = -1.0,
    config: Optional[Dict[str, Any]] = None,
    scaler: Optional[Any] = None,
    metrics: Optional[Dict[str, float]] = None,
) -> Path:
    """Save full training state checkpoint atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    state = {
        "epoch": epoch,
        "best_score": best_score,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config,
        "metrics": metrics,
    }
    torch.save(state, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def load_checkpoint(
    path: UnionPath,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load checkpoint into model (and optionally optimizer / AMP scaler)."""
    map_location = device if device is not None else "cpu"
    state = torch.load(Path(path), map_location=map_location, weights_only=False)

    # Allow loading either our full checkpoint dict or raw model weights.
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
        if optimizer is not None and state.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        return state

    model.load_state_dict(state)
    return {"epoch": 0, "best_score": -1.0, "metrics": None, "config": None}


class AverageMeter:
    """Track running average of scalar values."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


class MetricsLogger:
    """Append per-epoch training and validation metrics to a CSV file."""

    def __init__(self, csv_path: UnionPath) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: Optional[list] = None

    def log(self, row: Dict[str, Any]) -> None:
        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        if self._fieldnames is None:
            if file_exists:
                with self.csv_path.open("r", newline="") as f:
                    reader = csv.reader(f)
                    self._fieldnames = next(reader, list(row.keys()))
            else:
                self._fieldnames = list(row.keys())

        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
