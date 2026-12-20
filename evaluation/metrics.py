"""
Segmentation evaluation utilities for YOVO (TwinLiteNet / TwinLiteNet+).

All segmentation metrics derive from a dataset-level confusion matrix
(rows = ground truth, columns = prediction), accumulated across batches.

Conventions
-----------
* Undefined metrics (0/0) are returned as NaN and skipped by the mean
  reductions. A class absent from the GT but predicted gets IoU 0 (not NaN).
* Pixels whose target equals `ignore_index` are excluded.
* Shape mismatches / out-of-range labels raise ValueError.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn

__all__ = [
    "ConfusionMatrix",
    "MultiTaskSegmentationMetrics",
    "count_parameters",
    "count_macs",
]

NAN = float("nan")


def _nanmean(x: torch.Tensor) -> float:
    valid = ~torch.isnan(x)
    return x[valid].mean().item() if bool(valid.any()) else NAN


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    nan = torch.full_like(num, NAN)
    return torch.where(den > 0, num / den.clamp(min=1), nan)


class ConfusionMatrix:
    """Accumulates a (C, C) confusion matrix over batches.

    pred   : logits/probabilities (B, C, H, W)  -> argmax over dim 1
             or label map         (B, H, W)     (integer dtype)
    target : label map (B, H, W) with values in [0, C-1] or ignore_index
             or one-hot (B, C, H, W) (no ignore support; argmax is taken)
    """

    def __init__(self, num_classes: int = 2, ignore_index: Optional[int] = None):
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def reset(self) -> None:
        self.mat.zero_()

    # ------------------------------------------------------------------ input
    def _to_labels_pred(self, pred: torch.Tensor) -> torch.Tensor:
        C = self.num_classes
        if pred.ndim == 4:
            if pred.shape[1] != C:
                raise ValueError(
                    f"pred has {pred.shape[1]} channels, expected {C}")
            return pred.argmax(dim=1)
        if pred.ndim == 3:
            if pred.is_floating_point() or pred.dtype == torch.bool:
                if pred.dtype == torch.bool:
                    pred = pred.long()
                else:
                    raise ValueError(
                        "3-D pred must be an integer label map; pass 4-D "
                        "(B,C,H,W) for logits")
            if pred.numel() and (pred.min() < 0 or pred.max() >= C):
                raise ValueError(f"pred labels must be in [0, {C - 1}]")
            return pred.long()
        raise ValueError(f"pred must be 3-D or 4-D, got {tuple(pred.shape)}")

    def _to_labels_target(self, target: torch.Tensor) -> torch.Tensor:
        C = self.num_classes
        if target.ndim == 4:
            if target.shape[1] != C:
                raise ValueError(
                    f"one-hot target has {target.shape[1]} channels, expected {C}")
            return target.argmax(dim=1)
        if target.ndim == 3:
            t = target.long()
            valid = torch.ones_like(t, dtype=torch.bool)
            if self.ignore_index is not None:
                valid = t != self.ignore_index
            tv = t[valid]
            if tv.numel() and (tv.min() < 0 or tv.max() >= C):
                raise ValueError(
                    f"target labels must be in [0, {C - 1}]"
                    f"{'' if self.ignore_index is None else f' or {self.ignore_index}'}")
            return t
        raise ValueError(f"target must be 3-D or 4-D, got {tuple(target.shape)}")

    # ----------------------------------------------------------------- update
    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        p = self._to_labels_pred(pred)
        t = self._to_labels_target(target)
        if p.shape != t.shape:
            raise ValueError(
                f"Spatial/batch shape mismatch: pred {tuple(p.shape)} vs "
                f"target {tuple(t.shape)} (resize explicitly; no silent resize)")
        p, t = p.reshape(-1).cpu(), t.reshape(-1).cpu()
        if self.ignore_index is not None and target.ndim == 3:
            keep = t != self.ignore_index
            p, t = p[keep], t[keep]
        C = self.num_classes
        idx = t * C + p
        self.mat += torch.bincount(idx, minlength=C * C).reshape(C, C)

    def merge(self, other: "ConfusionMatrix") -> None:
        if other.num_classes != self.num_classes:
            raise ValueError("Cannot merge matrices with different num_classes")
        self.mat += other.mat

    # ---------------------------------------------------------------- compute
    def compute(self) -> Dict[str, object]:
        cm = self.mat.double()
        tp = cm.diag()
        gt = cm.sum(dim=1)
        pr = cm.sum(dim=0)
        total = cm.sum()
        fp, fn = pr - tp, gt - tp

        iou = _safe_div(tp, tp + fp + fn)
        recall = _safe_div(tp, gt)          # per-class accuracy
        precision = _safe_div(tp, pr)
        dice = _safe_div(2 * tp, 2 * tp + fp + fn)

        return {
            "confusion_matrix": self.mat.clone(),
            "iou": iou.tolist(),
            "recall": recall.tolist(),
            "precision": precision.tolist(),
            "dice": dice.tolist(),
            "mIoU": _nanmean(iou),
            "balanced_acc": _nanmean(recall),
            "pixel_acc": (tp.sum() / total).item() if total > 0 else NAN,
            "num_valid_pixels": int(total.item()),
        }


class MultiTaskSegmentationMetrics:
    """Drivable-area + lane metrics for two-head models.

    outputs / targets: sequence (drivable, lane) or mapping with keys
    'drivable' and 'lane'.
    ASSUMPTION (verify): class 1 is foreground for both tasks.
    """

    TASKS = ("drivable", "lane")

    def __init__(self, num_classes: int = 2, ignore_index: Optional[int] = None):
        self.cms = {t: ConfusionMatrix(num_classes, ignore_index) for t in self.TASKS}

    def reset(self) -> None:
        for cm in self.cms.values():
            cm.reset()

    @classmethod
    def _unpack(cls, x: Union[Sequence, Mapping], what: str):
        if isinstance(x, Mapping):
            missing = [t for t in cls.TASKS if t not in x]
            if missing:
                raise ValueError(f"{what} missing keys {missing}")
            return [x[t] for t in cls.TASKS]
        if isinstance(x, (tuple, list)) and len(x) == 2:
            return list(x)
        raise ValueError(f"{what} must be a mapping or a 2-sequence "
                         f"(drivable, lane)")

    def update(self, outputs, targets) -> None:
        outs = self._unpack(outputs, "outputs")
        tgts = self._unpack(targets, "targets")
        for task, o, t in zip(self.TASKS, outs, tgts):
            self.cms[task].update(o, t)

    def compute(self) -> Dict[str, object]:
        res = {t: self.cms[t].compute() for t in self.TASKS}
        lane_iou = res["lane"]["iou"]
        res["summary"] = {
            "drivable_mIoU": res["drivable"]["mIoU"],
            "drivable_pixel_acc": res["drivable"]["pixel_acc"],
            "lane_IoU": lane_iou[1],               # foreground class
            "lane_mIoU": res["lane"]["mIoU"],
            "lane_acc": res["lane"]["balanced_acc"],
        }
        return res


# ------------------------------------------------------------------ complexity
def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters. NOTE: a conv+BN re-parameterized (fused) model
    has a different count than the training graph (TwinLiteNet: 439,633 vs
    439,339); report which one you measured."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


@torch.no_grad()
def count_macs(model: nn.Module, input_size=(1, 3, 384, 640),
               device: Union[str, torch.device] = "cpu") -> float:
    """Multiply-accumulates for one forward pass (papers' 'FLOPs' = MACs).

    Uses torch.utils.flop_counter (PyTorch >= 2.1), which reports FLOPs as
    2*MACs for conv/matmul ops. Only ops known to the counter are included,
    so results may differ slightly from thop/fvcore numbers in the papers.
    """
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    model.eval().to(device)
    x = torch.zeros(*input_size, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    model.train(was_training)
    return fc.get_total_flops() / 2.0