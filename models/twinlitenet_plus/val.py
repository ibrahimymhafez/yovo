"""Validation loops for TwinLiteNet+ (multi-task and single-task).

Reuses ``evaluation.metrics.ConfusionMatrix`` from Member 6 so validation
metrics match the final evaluation scripts exactly.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import ConfusionMatrix
from .loss import SingleTaskLoss, TotalLoss, crop_letterbox
from .utils import AverageMeter, unpack_batch


def _safe_float(val: float) -> float:
    return 0.0 if math.isnan(val) else float(val)


def _align_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.shape[-2:] != targets.shape[-2:]:
        pad = (logits.shape[-2] - targets.shape[-2]) // 2
        if pad > 0:
            return crop_letterbox(logits, pad_top=pad, pad_bottom=pad)
    return logits


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: TotalLoss,
    device: torch.device,
    amp: bool = False,
    num_classes: int = 2,
    ignore_index: Optional[int] = None,
) -> Dict[str, float]:
    """Run multi-task validation and return averaged losses and IoU metrics."""
    model.eval()
    use_amp = amp and device.type == "cuda"

    meters = {
        "val_loss": AverageMeter(),
        "val_focal": AverageMeter(),
        "val_tversky": AverageMeter(),
        "val_da_focal": AverageMeter(),
        "val_da_tversky": AverageMeter(),
        "val_ll_focal": AverageMeter(),
        "val_ll_tversky": AverageMeter(),
    }
    da_cm = ConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)
    ll_cm = ConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)

    for batch in val_loader:
        images, (da_targets, ll_targets) = unpack_batch(batch, single_task=False)
        images = images.to(device, non_blocking=True)
        da_targets = da_targets.to(device, non_blocking=True)
        ll_targets = ll_targets.to(device, non_blocking=True)
        bs = images.shape[0]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            da_out, ll_out = model(images)
            da_out = _align_logits(da_out, da_targets)
            ll_out = _align_logits(ll_out, ll_targets)
            _, parts = criterion((da_out, ll_out), (da_targets, ll_targets))

        meters["val_loss"].update(parts["loss"], bs)
        meters["val_focal"].update(parts["focal"], bs)
        meters["val_tversky"].update(parts["tversky"], bs)
        meters["val_da_focal"].update(parts["da_focal"], bs)
        meters["val_da_tversky"].update(parts["da_tversky"], bs)
        meters["val_ll_focal"].update(parts["ll_focal"], bs)
        meters["val_ll_tversky"].update(parts["ll_tversky"], bs)

        da_cm.update(da_out.detach().cpu(), da_targets.detach().cpu())
        ll_cm.update(ll_out.detach().cpu(), ll_targets.detach().cpu())

    da_stats = da_cm.compute()
    ll_stats = ll_cm.compute()
    da_miou = _safe_float(da_stats["miou"])
    ll_iou = _safe_float(ll_stats["iou_per_class"][1])
    ll_miou = _safe_float(ll_stats["miou"])
    combined = 0.5 * (da_miou + ll_iou)

    results = {k: m.avg for k, m in meters.items()}
    results.update(
        {
            "da_miou": da_miou,
            "ll_iou": ll_iou,
            "ll_miou": ll_miou,
            "combined_score": combined,
        }
    )
    return results


@torch.no_grad()
def validate_singletask(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: SingleTaskLoss,
    device: torch.device,
    task: str = "DA",
    amp: bool = False,
    num_classes: int = 2,
    ignore_index: Optional[int] = None,
) -> Dict[str, float]:
    """Run single-task (DA or LL) validation."""
    model.eval()
    task = task.upper()
    use_amp = amp and device.type == "cuda"

    loss_m = AverageMeter()
    focal_m = AverageMeter()
    tversky_m = AverageMeter()
    cm = ConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)

    for batch in val_loader:
        images, targets = unpack_batch(batch, single_task=True)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bs = images.shape[0]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            da_out, ll_out = model(images)
            out = da_out if task == "DA" else ll_out
            out = _align_logits(out, targets)
            _, parts = criterion(out, targets)

        loss_m.update(parts["loss"], bs)
        focal_m.update(parts["focal"], bs)
        tversky_m.update(parts["tversky"], bs)
        cm.update(out.detach().cpu(), targets.detach().cpu())

    stats = cm.compute()
    miou = _safe_float(stats["miou"])
    fg_iou = _safe_float(stats["iou_per_class"][1])
    score = miou if task == "DA" else fg_iou
    return {
        "val_loss": loss_m.avg,
        "val_focal": focal_m.avg,
        "val_tversky": tversky_m.avg,
        "miou": miou,
        "fg_iou": fg_iou,
        "score": score,
    }
