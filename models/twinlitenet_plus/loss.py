"""Loss functions for TwinLiteNet+: Focal Loss + Tversky Loss.

Reuses the verified FocalLoss and TverskyLoss implementations from
``models.twinlitenet.loss`` and adds support for both multi-task (DA + LL)
and single-task (DA or LL) training with optional letterbox unpadding.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from models.twinlitenet.loss import FocalLoss, TverskyLoss


def crop_letterbox(
    logits: torch.Tensor,
    pad_top: int = 12,
    pad_bottom: int = 12,
) -> torch.Tensor:
    """Remove top/bottom letterbox padding from model logits if present."""
    if pad_top == 0 and pad_bottom == 0:
        return logits
    h = logits.shape[-2]
    end = h - pad_bottom if pad_bottom > 0 else h
    return logits[..., pad_top:end, :]


class TotalLoss(nn.Module):
    """Combined Focal + Tversky loss for TwinLiteNet+ multi-task or single-task."""

    def __init__(
        self,
        focal_gamma: float = 2.0,
        focal_alpha: Optional[Union[float, Sequence[float]]] = None,
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        tversky_smooth: float = 1.0,
        da_weight: float = 1.0,
        ll_weight: float = 1.0,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.da_weight = float(da_weight)
        self.ll_weight = float(ll_weight)
        self.focal = FocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
            ignore_index=ignore_index,
        )
        self.tversky = TverskyLoss(
            alpha=tversky_alpha,
            beta=tversky_beta,
            smooth=tversky_smooth,
            ignore_index=ignore_index,
        )

    def forward_head(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (total, focal, tversky) for a single segmentation head."""
        if logits.shape[-2:] != targets.shape[-2:]:
            pad = (logits.shape[-2] - targets.shape[-2]) // 2
            if pad > 0:
                logits = crop_letterbox(logits, pad_top=pad, pad_bottom=pad)
        f_loss = self.focal(logits, targets)
        t_loss = self.tversky(logits, targets)
        return f_loss + t_loss, f_loss, t_loss

    def forward(
        self,
        predictions: Tuple[torch.Tensor, torch.Tensor],
        targets: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Multi-task forward pass for (da_logits, ll_logits) and (da_targets, ll_targets)."""
        da_logits, ll_logits = predictions
        da_targets, ll_targets = targets

        da_total, da_focal, da_tversky = self.forward_head(da_logits, da_targets)
        ll_total, ll_focal, ll_tversky = self.forward_head(ll_logits, ll_targets)

        total = self.da_weight * da_total + self.ll_weight * ll_total
        parts = {
            "loss": float(total.detach().item()),
            "focal": float((da_focal + ll_focal).detach().item()),
            "tversky": float((da_tversky + ll_tversky).detach().item()),
            "da_focal": float(da_focal.detach().item()),
            "da_tversky": float(da_tversky.detach().item()),
            "ll_focal": float(ll_focal.detach().item()),
            "ll_tversky": float(ll_tversky.detach().item()),
        }
        return total, parts


class SingleTaskLoss(nn.Module):
    """Single-task Focal + Tversky loss for DA-only or LL-only training."""

    def __init__(
        self,
        task: str = "DA",
        focal_gamma: float = 2.0,
        focal_alpha: Optional[Union[float, Sequence[float]]] = None,
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        tversky_smooth: float = 1.0,
        ignore_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.task = task.upper()
        if self.task not in ("DA", "LL"):
            raise ValueError(f"SingleTaskLoss task must be 'DA' or 'LL', got {task!r}")
        self.base = TotalLoss(
            focal_gamma=focal_gamma,
            focal_alpha=focal_alpha,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            tversky_smooth=tversky_smooth,
            ignore_index=ignore_index,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, f_loss, t_loss = self.base.forward_head(logits, targets)
        return total, {
            "loss": float(total.detach().item()),
            "focal": float(f_loss.detach().item()),
            "tversky": float(t_loss.detach().item()),
        }

