"""Loss functions for TwinLiteNet: Focal Loss + Tversky Loss per head.

Paper: TwinLiteNet (arXiv:2307.10705v5), Sec. III.B:
    Loss_total = Loss_focal + Loss_tversky   (computed for each decoder head)

Note on Eq. (2) of the paper:
    The paper prints a minus-sign typo in the Tversky denominator
    (TP - alpha*FN - beta*FP). We implement the standard Tversky Loss
    (Salehi et al., 2017):
        Tversky = (TP + smooth) / (TP + alpha*FN + beta*FP + smooth)
        Loss    = sum_c (1 - Tversky_c)
"""
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_targets(
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Accept integer class masks (B, H, W) or one-hot/soft masks (B, C, H, W).

    Returns:
        target_idx: (B, H, W) long tensor of class indices
        target_onehot: (B, C, H, W) float tensor
        valid_mask: (B, 1, H, W) bool tensor if ignore_index is set, else None
    """
    if targets.ndim == 3:
        target_idx = targets.long()
        if ignore_index is not None:
            valid_mask = target_idx != ignore_index
            safe_idx = target_idx.masked_fill(~valid_mask, 0)
            target_onehot = F.one_hot(safe_idx, num_classes).permute(0, 3, 1, 2).float()
            valid_mask = valid_mask.unsqueeze(1)
        else:
            valid_mask = None
            target_onehot = F.one_hot(target_idx, num_classes).permute(0, 3, 1, 2).float()
        return target_idx, target_onehot, valid_mask

    if targets.ndim == 4:
        if targets.shape[1] != num_classes:
            raise ValueError(
                f"Expected {num_classes} target channels, got {targets.shape[1]}"
            )
        target_onehot = targets.float()
        target_idx = target_onehot.argmax(dim=1)
        valid_mask = None
        if ignore_index is not None:
            # One-hot targets rarely encode ignore_index, so keep all pixels valid.
            valid_mask = torch.ones(
                (targets.shape[0], 1, targets.shape[2], targets.shape[3]),
                dtype=torch.bool,
                device=targets.device,
            )
        return target_idx, target_onehot, valid_mask

    raise ValueError(
        f"Expected target shape (B, H, W) or (B, C, H, W), got {tuple(targets.shape)}"
    )


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Lin et al., 2017; TwinLiteNet Eq. 1).

    Computes softmax/log_softmax in float32 for numerical stability under AMP,
    which is also important because TwinLiteNet's final UPx2 block ends with
    BatchNorm + PReLU rather than unconstrained linear logits.
    """

    def __init__(
        self,
        alpha: Optional[Union[float, Sequence[float]]] = 0.25,
        gamma: float = 2.0,
        ignore_index: Optional[int] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def _alpha_weight(
        self, num_classes: int, target_onehot: torch.Tensor, device: torch.device
    ) -> Optional[torch.Tensor]:
        if self.alpha is None:
            return None
        if isinstance(self.alpha, (int, float)):
            if num_classes == 2:
                # Standard binary convention: alpha weights foreground (class 1),
                # (1 - alpha) weights background (class 0).
                weights = torch.tensor([1.0 - self.alpha, self.alpha], device=device)
            else:
                return torch.full_like(target_onehot, float(self.alpha))
        else:
            if len(self.alpha) != num_classes:
                raise ValueError(
                    f"alpha length ({len(self.alpha)}) must match num_classes ({num_classes})"
                )
            weights = torch.tensor(self.alpha, dtype=torch.float32, device=device)
        return weights.view(1, num_classes, 1, 1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"Expected logits shape (B, C, H, W), got {tuple(logits.shape)}")

        num_classes = logits.shape[1]
        logits_fp32 = logits.float()
        _, target_onehot, valid_mask = _prepare_targets(
            targets, num_classes=num_classes, ignore_index=self.ignore_index
        )

        log_probs = F.log_softmax(logits_fp32, dim=1)
        probs = log_probs.exp()
        focal_factor = (1.0 - probs).clamp(min=0.0).pow(self.gamma)
        loss = -target_onehot * focal_factor * log_probs

        alpha_w = self._alpha_weight(num_classes, target_onehot, logits_fp32.device)
        if alpha_w is not None:
            loss = alpha_w * loss

        # Sum across classes -> (B, 1, H, W)
        loss = loss.sum(dim=1, keepdim=True)

        if valid_mask is not None:
            loss = loss * valid_mask.float()
            if self.reduction == "mean":
                denom = valid_mask.float().sum().clamp(min=1.0)
                return loss.sum() / denom
            if self.reduction == "sum":
                return loss.sum()
            return loss.squeeze(1)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss.squeeze(1)


class TverskyLoss(nn.Module):
    """Multi-class Tversky Loss (Salehi et al., 2017; corrected TwinLiteNet Eq. 2).

    alpha controls false-negative penalty; beta controls false-positive penalty.
    Setting alpha == beta == 0.5 recovers soft Dice loss.
    """

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        smooth: float = 1e-6,
        ignore_index: Optional[int] = None,
        reduction: str = "sum",
    ):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"Expected logits shape (B, C, H, W), got {tuple(logits.shape)}")

        num_classes = logits.shape[1]
        probs = F.softmax(logits.float(), dim=1)
        _, target_onehot, valid_mask = _prepare_targets(
            targets, num_classes=num_classes, ignore_index=self.ignore_index
        )

        if valid_mask is not None:
            m = valid_mask.float()
            probs = probs * m
            target_onehot = target_onehot * m

        dims = (0, 2, 3)
        tp = (probs * target_onehot).sum(dim=dims)
        fn = ((1.0 - probs) * target_onehot).sum(dim=dims)
        fp = (probs * (1.0 - target_onehot)).sum(dim=dims)

        tversky_index = (tp + self.smooth) / (
            tp + self.alpha * fn + self.beta * fp + self.smooth
        )
        per_class_loss = 1.0 - tversky_index

        if self.reduction == "sum":
            return per_class_loss.sum()
        if self.reduction == "mean":
            return per_class_loss.mean()
        return per_class_loss


class TotalLoss(nn.Module):
    """Combined multi-task loss for TwinLiteNet (drivable area + lane line).

    Computes Focal + Tversky for each decoder head and sums them according to
    the configured weights. Returns ``(total_loss, components_dict)``.
    """

    def __init__(
        self,
        focal_alpha: Optional[Union[float, Sequence[float]]] = 0.25,
        focal_gamma: float = 2.0,
        da_tversky_alpha: float = 0.7,
        da_tversky_beta: float = 0.3,
        ll_tversky_alpha: float = 0.7,
        ll_tversky_beta: float = 0.3,
        tversky_smooth: float = 1e-6,
        tversky_reduction: str = "sum",
        focal_weight: float = 1.0,
        tversky_weight: float = 1.0,
        da_weight: float = 1.0,
        ll_weight: float = 1.0,
        ignore_index: Optional[int] = None,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.da_weight = da_weight
        self.ll_weight = ll_weight

        self.da_focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, ignore_index=ignore_index)
        self.ll_focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, ignore_index=ignore_index)
        self.da_tversky = TverskyLoss(
            alpha=da_tversky_alpha,
            beta=da_tversky_beta,
            smooth=tversky_smooth,
            ignore_index=ignore_index,
            reduction=tversky_reduction,
        )
        self.ll_tversky = TverskyLoss(
            alpha=ll_tversky_alpha,
            beta=ll_tversky_beta,
            smooth=tversky_smooth,
            ignore_index=ignore_index,
            reduction=tversky_reduction,
        )

    def forward(
        self,
        outputs: Tuple[torch.Tensor, torch.Tensor],
        targets: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        da_out, ll_out = outputs
        da_target, ll_target = targets

        da_focal = self.da_focal(da_out, da_target)
        da_tversky = self.da_tversky(da_out, da_target)
        ll_focal = self.ll_focal(ll_out, ll_target)
        ll_tversky = self.ll_tversky(ll_out, ll_target)

        da_loss = self.focal_weight * da_focal + self.tversky_weight * da_tversky
        ll_loss = self.focal_weight * ll_focal + self.tversky_weight * ll_tversky
        total = self.da_weight * da_loss + self.ll_weight * ll_loss

        components = {
            "total": float(total.detach().item()),
            "focal": float((da_focal + ll_focal).detach().item()),
            "tversky": float((da_tversky + ll_tversky).detach().item()),
            "da_focal": float(da_focal.detach().item()),
            "da_tversky": float(da_tversky.detach().item()),
            "ll_focal": float(ll_focal.detach().item()),
            "ll_tversky": float(ll_tversky.detach().item()),
        }
        return total, components
