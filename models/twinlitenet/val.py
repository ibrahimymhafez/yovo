"""Validation loop and dataset-level IoU/mIoU tracking for TwinLiteNet.

Reports:
  - Drivable Area mIoU (mean over background and foreground, paper Table II)
  - Lane Line IoU      (foreground class IoU, paper Table III)
  - Combined score     (0.5 * (da_miou + ll_iou), used to select best.pth)

Kept standalone so Member 6 can later plug in or reuse ``evaluation/metrics.py``.
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .loss import TotalLoss
from .utils import AverageMeter, unpack_batch


class SegmentationConfusionMatrix:
    """Exact dataset-level confusion matrix for semantic segmentation."""

    def __init__(self, num_classes: int = 2, ignore_index: Optional[int] = None) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.mat = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predicted class indices (B, H, W) and targets (B, H, W) or (B, C, H, W)."""
        if targets.ndim == 4:
            targets = targets.argmax(dim=1)
        preds = preds.detach().reshape(-1).to("cpu", dtype=torch.int64)
        targets = targets.detach().reshape(-1).to("cpu", dtype=torch.int64)

        valid = (targets >= 0) & (targets < self.num_classes)
        if self.ignore_index is not None:
            valid = valid & (targets != self.ignore_index)

        preds = preds[valid]
        targets = targets[valid]
        inds = self.num_classes * targets + preds
        self.mat += torch.bincount(inds, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def compute_iou(self) -> torch.Tensor:
        """Return per-class IoU tensor of shape (num_classes,)."""
        mat = self.mat.float()
        tp = torch.diag(mat)
        union = mat.sum(dim=1) + mat.sum(dim=0) - tp
        return torch.where(union > 0, tp / union.clamp(min=1.0), torch.zeros_like(tp))

    def miou(self) -> float:
        """Mean IoU across classes that appear in ground truth or predictions."""
        mat = self.mat.float()
        union = mat.sum(dim=1) + mat.sum(dim=0) - torch.diag(mat)
        iou = self.compute_iou()
        valid = union > 0
        if not valid.any():
            return 0.0
        return float(iou[valid].mean().item())

    def class_iou(self, class_idx: int = 1) -> float:
        """IoU for a single class (default 1 = foreground)."""
        return float(self.compute_iou()[class_idx].item())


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
    """Run one validation pass and return averaged losses and IoU metrics."""
    model.eval()
    use_amp = amp and device.type == "cuda"

    loss_meters = {
        "val_loss": AverageMeter(),
        "val_focal": AverageMeter(),
        "val_tversky": AverageMeter(),
        "val_da_focal": AverageMeter(),
        "val_da_tversky": AverageMeter(),
        "val_ll_focal": AverageMeter(),
        "val_ll_tversky": AverageMeter(),
    }
    da_cm = SegmentationConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)
    ll_cm = SegmentationConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)

    for batch in val_loader:
        images, (da_targets, ll_targets) = unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        if not images.is_floating_point():
            images = images.float() / 255.0
        da_targets = da_targets.to(device, non_blocking=True)
        ll_targets = ll_targets.to(device, non_blocking=True)
        batch_size = images.shape[0]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            da_out, ll_out = model(images)
            _, parts = criterion((da_out, ll_out), (da_targets, ll_targets))

        loss_meters["val_loss"].update(parts["total"], batch_size)
        loss_meters["val_focal"].update(parts["focal"], batch_size)
        loss_meters["val_tversky"].update(parts["tversky"], batch_size)
        loss_meters["val_da_focal"].update(parts["da_focal"], batch_size)
        loss_meters["val_da_tversky"].update(parts["da_tversky"], batch_size)
        loss_meters["val_ll_focal"].update(parts["ll_focal"], batch_size)
        loss_meters["val_ll_tversky"].update(parts["ll_tversky"], batch_size)

        da_cm.update(da_out.argmax(dim=1), da_targets)
        ll_cm.update(ll_out.argmax(dim=1), ll_targets)

    da_miou = da_cm.miou()
    da_iou = da_cm.class_iou(1) if num_classes > 1 else da_cm.class_iou(0)
    ll_iou = ll_cm.class_iou(1) if num_classes > 1 else ll_cm.class_iou(0)
    ll_miou = ll_cm.miou()

    results = {name: meter.avg for name, meter in loss_meters.items()}
    results.update(
        {
            "da_miou": da_miou,
            "da_iou": da_iou,
            "ll_iou": ll_iou,
            "ll_miou": ll_miou,
            "score": 0.5 * (da_miou + ll_iou),
        }
    )
    return results
