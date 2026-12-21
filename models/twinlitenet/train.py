"""Training script for TwinLiteNet (Member 2).

Supports:
  - Official repo defaults: Adam (lr=5e-4, wd=5e-4), poly LR decay (power=0.9),
    Focal + Tversky loss per head, 100 epochs, batch size 16.
  - Configurable gradient accumulation and AMP for smaller GPUs (e.g. 6 GB VRAM).
  - Atomic checkpoint saving (last.pth, best.pth, optional periodic snapshots),
    full state resume, and CSV metric logging.
  - Synthetic dataset mode (--synthetic) for end-to-end smoke testing before
    Member 5 merges BDD100K loading in ``models/twinlitenet/DataSet.py``.

Example smoke test:
    python3 -m models.twinlitenet.train --synthetic --max-epochs 2 --batch-size 2
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Allow running directly as `python3 models/twinlitenet/train.py` as well as `-m`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from configs.twinlitenet.config import TrainConfig
from models.twinlitenet.loss import TotalLoss
from models.twinlitenet.model import TwinLiteNet
from models.twinlitenet.utils import (
    AverageMeter,
    MetricsLogger,
    build_optimizer,
    get_device,
    load_checkpoint,
    poly_lr_scheduler,
    save_checkpoint,
    set_seed,
    unpack_batch,
)
from models.twinlitenet.val import validate


class SyntheticDrivingDataset(Dataset):
    """Random driving-like tensors for testing the training loop without BDD100K."""

    def __init__(self, size: int = 16, height: int = 360, width: int = 640, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(size, 3, height, width, generator=gen)

        da = torch.zeros(size, height, width, dtype=torch.long)
        ll = torch.zeros(size, height, width, dtype=torch.long)
        # Put a simple drivable rectangle in the lower half and two thin vertical lanes.
        da[:, height // 2 :, width // 4 : (3 * width) // 4] = 1
        ll[:, height // 2 :, width // 3 : width // 3 + 2] = 1
        ll[:, height // 2 :, (2 * width) // 3 : (2 * width) // 3 + 2] = 1
        self.da = da
        self.ll = ll

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.images[idx], (self.da[idx], self.ll[idx])


def build_criterion(config: TrainConfig) -> TotalLoss:
    return TotalLoss(
        focal_alpha=config.focal_alpha,
        focal_gamma=config.focal_gamma,
        da_tversky_alpha=config.da_tversky_alpha,
        da_tversky_beta=config.da_tversky_beta,
        ll_tversky_alpha=config.ll_tversky_alpha,
        ll_tversky_beta=config.ll_tversky_beta,
        tversky_smooth=config.tversky_smooth,
        tversky_reduction=config.tversky_reduction,
        focal_weight=config.loss_focal_weight,
        tversky_weight=config.loss_tversky_weight,
        da_weight=config.loss_da_weight,
        ll_weight=config.loss_ll_weight,
        ignore_index=config.ignore_index,
    )


def build_dataloaders(config: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation DataLoaders.

    When ``config.synthetic`` is True, returns synthetic loaders so the loop
    can run before Member 5 implements ``models/twinlitenet/DataSet.py``.
    """
    if config.synthetic:
        train_ds = SyntheticDrivingDataset(
            size=config.synthetic_train_size,
            height=config.img_height,
            width=config.img_width,
            seed=config.seed,
        )
        val_ds = SyntheticDrivingDataset(
            size=config.synthetic_val_size,
            height=config.img_height,
            width=config.img_width,
            seed=config.seed + 1,
        )
        train_loader = DataLoader(
            train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0
        )
        return train_loader, val_loader

    from models.twinlitenet.DataSet import build_twinlitenet_dataloaders

    return build_twinlitenet_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        seed=config.seed,
    )


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: TotalLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    amp: bool = False,
    grad_accum_steps: int = 1,
    grad_clip_norm: Optional[float] = None,
) -> Dict[str, float]:
    """Train for one epoch with optional AMP and gradient accumulation."""
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    model.train()
    use_amp = amp and device.type == "cuda"
    meters = {
        "train_loss": AverageMeter(),
        "train_focal": AverageMeter(),
        "train_tversky": AverageMeter(),
        "train_da_focal": AverageMeter(),
        "train_da_tversky": AverageMeter(),
        "train_ll_focal": AverageMeter(),
        "train_ll_tversky": AverageMeter(),
    }

    optimizer.zero_grad(set_to_none=True)
    num_batches = len(train_loader)

    for step, batch in enumerate(train_loader):
        images, (da_targets, ll_targets) = unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        if not images.is_floating_point():
            images = images.float() / 255.0
        da_targets = da_targets.to(device, non_blocking=True)
        ll_targets = ll_targets.to(device, non_blocking=True)
        batch_size = images.shape[0]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss, parts = criterion(outputs, (da_targets, ll_targets))
            # Scale loss for the actual number of micro-batches in the final window.
            window_start = (step // grad_accum_steps) * grad_accum_steps
            window_size = min(grad_accum_steps, num_batches - window_start)
            scaled_loss = loss / float(window_size)

        if use_amp and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = ((step + 1) % grad_accum_steps == 0) or (step + 1 == num_batches)
        if should_step:
            if grad_clip_norm is not None:
                if use_amp and scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        meters["train_loss"].update(parts["total"], batch_size)
        meters["train_focal"].update(parts["focal"], batch_size)
        meters["train_tversky"].update(parts["tversky"], batch_size)
        meters["train_da_focal"].update(parts["da_focal"], batch_size)
        meters["train_da_tversky"].update(parts["da_tversky"], batch_size)
        meters["train_ll_focal"].update(parts["ll_focal"], batch_size)
        meters["train_ll_tversky"].update(parts["ll_tversky"], batch_size)

    return {name: meter.avg for name, meter in meters.items()}


def train(
    config: TrainConfig,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    model: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """Run full TwinLiteNet training with validation, logging, and checkpointing."""
    set_seed(config.seed)
    device = get_device(config.device)
    use_amp = config.amp and device.type == "cuda"

    if train_loader is None or val_loader is None:
        train_loader, val_loader = build_dataloaders(config)

    if model is None:
        model = TwinLiteNet(
            p=config.model_p,
            q=config.model_q,
            feat_channels=config.feat_channels,
            num_classes=config.num_classes,
            in_channels=config.in_channels,
        )
    model = model.to(device)

    criterion = build_criterion(config)
    optimizer = build_optimizer(model, config)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None

    start_epoch = 0
    best_score = -1.0
    if config.resume:
        ckpt = load_checkpoint(
            config.resume, model, optimizer=optimizer, scaler=scaler, device=device
        )
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"Resumed from {config.resume} at epoch {start_epoch} (best_score={best_score:.4f})")

    save_dir = Path(config.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(save_dir / "history.csv")

    last_summary: Dict[str, float] = {}
    for epoch in range(start_epoch, config.max_epochs):
        t0 = time.perf_counter()
        lr = poly_lr_scheduler(
            optimizer,
            init_lr=config.lr,
            epoch=epoch,
            max_epochs=config.max_epochs,
            power=config.poly_power,
        )

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=use_amp,
            grad_accum_steps=config.grad_accum_steps,
            grad_clip_norm=config.grad_clip_norm,
        )

        val_metrics: Dict[str, float] = {}
        run_val = ((epoch + 1) % config.val_interval == 0) or (epoch + 1 == config.max_epochs)
        if run_val:
            val_metrics = validate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                amp=use_amp,
                num_classes=config.num_classes,
                ignore_index=config.ignore_index,
            )
            score = val_metrics["score"]
            if score > best_score:
                best_score = score
                save_checkpoint(
                    save_dir / "best.pth",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_score=best_score,
                    config=config.to_dict(),
                    scaler=scaler,
                    metrics=val_metrics,
                )

        elapsed = time.perf_counter() - t0
        row = {"epoch": epoch, "lr": lr, "time_s": round(elapsed, 3), **train_metrics, **val_metrics}
        logger.log(row)
        last_summary = {"epoch": epoch, "best_score": best_score, **train_metrics, **val_metrics}

        save_checkpoint(
            save_dir / "last.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_score=best_score,
            config=config.to_dict(),
            scaler=scaler,
            metrics=val_metrics or None,
        )
        if config.save_every > 0 and (epoch + 1) % config.save_every == 0:
            save_checkpoint(
                save_dir / f"epoch_{epoch + 1}.pth",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_score=best_score,
                config=config.to_dict(),
                scaler=scaler,
                metrics=val_metrics or None,
            )

        msg = (
            f"Epoch [{epoch + 1}/{config.max_epochs}] "
            f"lr={lr:.2e} train_loss={train_metrics['train_loss']:.4f}"
        )
        if val_metrics:
            msg += (
                f" val_loss={val_metrics['val_loss']:.4f}"
                f" da_mIoU={val_metrics['da_miou']:.4f}"
                f" ll_IoU={val_metrics['ll_iou']:.4f}"
                f" best={best_score:.4f}"
            )
        msg += f" ({elapsed:.2f}s)"
        print(msg)

    return last_summary


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train TwinLiteNet")
    parser.add_argument("--img-height", type=int, default=defaults.img_height)
    parser.add_argument("--img-width", type=int, default=defaults.img_width)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accum_steps)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--poly-power", type=float, default=defaults.poly_power)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--grad-clip-norm", type=float, default=defaults.grad_clip_norm)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--save-dir", type=str, default=defaults.save_dir)
    parser.add_argument("--save-every", type=int, default=defaults.save_every)
    parser.add_argument("--val-interval", type=int, default=defaults.val_interval)
    parser.add_argument("--resume", type=str, default=defaults.resume)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-train-size", type=int, default=defaults.synthetic_train_size)
    parser.add_argument("--synthetic-val-size", type=int, default=defaults.synthetic_val_size)
    args = parser.parse_args()

    return TrainConfig(
        img_height=args.img_height,
        img_width=args.img_width,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        poly_power=args.poly_power,
        num_workers=args.num_workers,
        device=args.device,
        amp=not args.no_amp,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
        save_dir=args.save_dir,
        save_every=args.save_every,
        val_interval=args.val_interval,
        resume=args.resume,
        synthetic=args.synthetic,
        synthetic_train_size=args.synthetic_train_size,
        synthetic_val_size=args.synthetic_val_size,
    )


if __name__ == "__main__":
    train(parse_args())
