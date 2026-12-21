"""Single-task (DA or LL) training pipeline for TwinLiteNet+.

Usage (from repo root):
    python -m models.twinlitenet_plus.train_singletask --config nano --task DA --data-root /path/to/bdd100k
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .BDD100K import build_twinlitenet_plus_dataloaders
from .loss import SingleTaskLoss
from .model import TwinLiteNetPlus
from .utils import (
    AverageMeter,
    ModelEMA,
    append_metrics_csv,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    load_hyperparameters,
    save_checkpoint,
    set_seed,
    unpack_batch,
)
from .val import validate_singletask


def train_one_epoch_singletask(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: SingleTaskLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    task: str = "DA",
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[ModelEMA] = None,
    amp: bool = False,
    grad_clip: Optional[float] = 10.0,
) -> Dict[str, float]:
    """Run one single-task training epoch."""
    model.train()
    task = task.upper()
    use_amp = amp and device.type == "cuda"

    loss_m = AverageMeter()
    focal_m = AverageMeter()
    tversky_m = AverageMeter()

    for batch in train_loader:
        images, targets = unpack_batch(batch, single_task=True)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        bs = images.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            da_out, ll_out = model(images)
            out = da_out if task == "DA" else ll_out
            loss, parts = criterion(out, targets)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip is not None and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        loss_m.update(parts["loss"], bs)
        focal_m.update(parts["focal"], bs)
        tversky_m.update(parts["tversky"], bs)

    return {
        "train_loss": loss_m.avg,
        "train_focal": focal_m.avg,
        "train_tversky": tversky_m.avg,
    }


def fit_singletask(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    hyp: Mapping[str, Any],
    task: str,
    save_dir: Path,
    device: torch.device,
    resume_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full single-task training loop with validation, EMA, and checkpointing."""
    task = task.upper()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / f"metrics_{task.lower()}.csv"

    criterion = SingleTaskLoss(
        task=task,
        focal_gamma=float(hyp.get("focal_gamma", 2.0)),
        focal_alpha=hyp.get("focal_alpha", None),
        tversky_alpha=float(hyp.get("tversky_alpha", 0.7)),
        tversky_beta=float(hyp.get("tversky_beta", 0.3)),
        tversky_smooth=float(hyp.get("tversky_smooth", 1.0)),
    )
    optimizer = build_optimizer(model, hyp)
    scheduler = build_scheduler(optimizer, hyp)

    use_ema = bool(hyp.get("ema", True))
    ema = ModelEMA(model, decay=float(hyp.get("ema_decay", 0.9999))) if use_ema else None
    use_amp = bool(hyp.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    grad_clip = hyp.get("grad_clip", 10.0)

    start_epoch = 0
    best_score = -1.0
    if resume_path is not None:
        start_epoch, best_score = load_checkpoint(
            resume_path, model, optimizer, scheduler, ema, device=device
        )

    epochs = int(hyp.get("epochs", 100))
    history = []

    for epoch in range(start_epoch, epochs):
        lr_now = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch_singletask(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            task=task,
            scaler=scaler,
            ema=ema,
            amp=use_amp,
            grad_clip=grad_clip,
        )
        scheduler.step()

        eval_model = ema.ema if ema is not None else model
        val_metrics = validate_singletask(
            model=eval_model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            task=task,
            amp=use_amp,
        )

        row = {"epoch": epoch + 1, "lr": lr_now, **train_metrics, **val_metrics}
        history.append(row)
        append_metrics_csv(csv_path, row)

        score = val_metrics["score"]
        is_best = score > best_score
        if is_best:
            best_score = score

        save_checkpoint(
            save_dir / "last.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_score=best_score,
            hyp=hyp,
            ema=ema,
            metrics=val_metrics,
        )
        if is_best:
            save_checkpoint(
                save_dir / "best.pth",
                model=eval_model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_score=best_score,
                hyp=hyp,
                ema=ema,
                metrics=val_metrics,
            )

    return {"best_score": best_score, "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TwinLiteNet+ (single-task)")
    parser.add_argument("--config", type=str, default="nano")
    parser.add_argument("--task", type=str, required=True, choices=["DA", "LL"])
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--layout", type=str, default="twinlitenet_plus")
    parser.add_argument("--save-dir", type=str, default="results/twinlitenet_plus_single")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "ema": False if args.no_ema else None,
        "amp": False if args.no_amp else None,
    }
    hyp = load_hyperparameters(args.config, overrides=overrides)
    set_seed(int(hyp.get("seed", 42)))

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model_name = str(hyp.get("model", "nano"))
    model = TwinLiteNetPlus(config=model_name).to(device)

    train_loader, val_loader = build_twinlitenet_plus_dataloaders(
        root=args.data_root,
        layout=args.layout,
        task=args.task,
        hyp=hyp,
        batch_size=int(hyp.get("batch_size", 16)),
        num_workers=int(hyp.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        seed=int(hyp.get("seed", 42)),
    )

    save_dir = Path(args.save_dir) / f"{model_name}_{args.task.lower()}"
    resume_path = Path(args.resume) if args.resume else None
    fit_singletask(
        model, train_loader, val_loader, hyp, args.task, save_dir, device, resume_path=resume_path
    )


if __name__ == "__main__":
    main()

