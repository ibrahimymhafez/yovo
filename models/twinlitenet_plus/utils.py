"""Training utilities for TwinLiteNet+: YAML config, EMA, LR schedule, checkpoints."""

from __future__ import annotations

import copy
import csv
import math
import random
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from .const import HYP_DIR, VALID_CONFIGS



def _parse_simple_yaml(content: str) -> Dict[str, Any]:
    """Minimal key: value YAML parser fallback when PyYAML is not installed."""
    data: Dict[str, Any] = {}
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = [part.strip() for part in line.split(":", 1)]
        low = v.lower()
        if low in ("null", "none", "~", ""):
            parsed: Any = None
        elif low == "true":
            parsed = True
        elif low == "false":
            parsed = False
        else:
            try:
                parsed = int(v)
            except ValueError:
                try:
                    parsed = float(v)
                except ValueError:
                    parsed = v.strip("'\"")
        data[k] = parsed
    return data

def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hyperparameters(
    config: Union[str, Path] = "nano",
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML hyperparameter file by model name or explicit file path."""
    path = Path(config)
    if not path.exists():
        name = str(config).lower()
        if name in VALID_CONFIGS:
            path = HYP_DIR / f"{name}.yaml"
        else:
            raise FileNotFoundError(
                f"Config {config!r} not found as a path or in {VALID_CONFIGS}"
            )

    with open(path, "r", encoding="utf-8") as f:
        if yaml is not None:
            hyp: Dict[str, Any] = yaml.safe_load(f) or {}
        else:
            hyp = _parse_simple_yaml(f.read())

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                hyp[k] = v
    return hyp


class AverageMeter:
    """Tracks running average of scalar values."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


class ModelEMA:
    """Exponential Moving Average of model weights (used in TwinLiteNet+)."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        updates: int = 0,
    ) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = updates
        self.decay = lambda x: decay * (1.0 - math.exp(-x / 2000.0))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device), alpha=1.0 - d)
            else:
                v.copy_(msd[k].detach().to(v.device))

    def state_dict(self) -> Dict[str, Any]:
        return {"ema": self.ema.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.ema.load_state_dict(state["ema"])
        self.updates = int(state.get("updates", 0))


def build_optimizer(model: nn.Module, hyp: Mapping[str, Any]) -> torch.optim.Optimizer:
    """Create Adam or AdamW optimizer from hyperparameters."""
    opt_name = str(hyp.get("optimizer", "adamw")).lower()
    lr = float(hyp.get("lr", 5e-4))
    wd = float(hyp.get("weight_decay", 1e-4))
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer {opt_name!r}; expected 'adam' or 'adamw'")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    hyp: Mapping[str, Any],
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create warmup + polynomial or cosine LR scheduler (stepped per epoch)."""
    epochs = max(int(hyp.get("epochs", 100)), 1)
    warmup = max(int(hyp.get("warmup_epochs", 3)), 0)
    lr = float(hyp.get("lr", 5e-4))
    min_lr = float(hyp.get("min_lr", 1e-6))
    min_factor = min_lr / max(lr, 1e-12)
    sched_type = str(hyp.get("scheduler", "poly")).lower()
    power = float(hyp.get("poly_power", 0.9))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(epochs - warmup, 1))
        progress = min(max(progress, 0.0), 1.0)
        if sched_type == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            factor = (1.0 - progress) ** power
        return min_factor + (1.0 - min_factor) * factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def unpack_batch(
    batch: Any,
    single_task: bool = False,
) -> Tuple[torch.Tensor, Any]:
    """Unpack BDD100K DataLoader batch and normalize uint8 images to float32 [0, 1].

    Supports both:
      - ``(paths, images, targets)`` from ``TwinLiteNetPlusDataset``
      - ``(images, targets)`` from synthetic/unit-test loaders
    """
    if len(batch) == 3:
        _, images, targets = batch
    elif len(batch) == 2:
        images, targets = batch
    else:
        raise ValueError(f"Unexpected batch tuple length: {len(batch)}")

    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.dtype == torch.uint8:
        images = images.float().div_(255.0)
    else:
        images = images.float()

    if single_task:
        if not torch.is_tensor(targets):
            targets = torch.as_tensor(targets)
        return images, targets

    da_t, ll_t = targets
    if not torch.is_tensor(da_t):
        da_t = torch.as_tensor(da_t)
    if not torch.is_tensor(ll_t):
        ll_t = torch.as_tensor(ll_t)
    return images, (da_t, ll_t)


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_score: float,
    hyp: Mapping[str, Any],
    ema: Optional[ModelEMA] = None,
    metrics: Optional[Mapping[str, float]] = None,
) -> None:
    """Save training state to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "best_score": best_score,
        "model_config": hyp.get("model", "nano"),
        "hyp": dict(hyp),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "metrics": dict(metrics) if metrics is not None else {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[int, float]:
    """Load checkpoint and return ``(start_epoch, best_score)``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema.load_state_dict(ckpt["ema_state_dict"])
    return int(ckpt.get("epoch", 0)) + 1, float(ckpt.get("best_score", 0.0))


def append_metrics_csv(csv_path: Union[str, Path], row: Mapping[str, Any]) -> None:
    """Append one epoch's metrics row to a CSV log file."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    fieldnames = list(row.keys())
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

