"""Multi-task training pipeline for TwinLiteNet+.

Usage (from repo root):
    python -m models.twinlitenet_plus.train --config nano --data-root /path/to/bdd100k
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .BDD100K import build_twinlitenet_plus_dataloaders
from .loss import TotalLoss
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
from .val import validate


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: TotalLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[ModelEMA] = None,
    amp: bool = False,
    grad_clip: Optional[float] = 10.0,
) -> Dict[str, float]:
    """Run one training epoch and return averaged loss metrics."""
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

    import time
    _t0, _nb = time.perf_counter(), len(train_loader)
    for _step, batch in enumerate(train_loader, 1):
        images, (da_targets, ll_targets) = unpack_batch(batch, single_task=False)
        images = images.to(device, non_blocking=True)
        da_targets = da_targets.to(device, non_blocking=True)
        ll_targets = ll_targets.to(device, non_blocking=True)
        bs = images.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            da_out, ll_out = model(images)
            loss, parts = criterion((da_out, ll_out), (da_targets, ll_targets))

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

        meters["train_loss"].update(parts["loss"], bs)
        meters["train_focal"].update(parts["focal"], bs)
        meters["train_tversky"].update(parts["tversky"], bs)
        meters["train_da_focal"].update(parts["da_focal"], bs)
        meters["train_da_tversky"].update(parts["da_tversky"], bs)
        meters["train_ll_focal"].update(parts["ll_focal"], bs)
        meters["train_ll_tversky"].update(parts["ll_tversky"], bs)
        if _step == 1 or _step % 100 == 0 or _step == _nb:
            _el = time.perf_counter() - _t0
            _eta = (_el / _step) * (_nb - _step) / 60.0
            print(f"  [{_step}/{_nb}] loss={meters['train_loss'].avg:.4f} | {_el:.0f}s | ETA {_eta:.1f}m", flush=True)

    return {k: m.avg for k, m in meters.items()}


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    hyp: Mapping[str, Any],
    save_dir: Path,
    device: torch.device,
    resume_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full multi-epoch training, validation, EMA, CSV logging, and checkpointing."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "metrics.csv"

    criterion = TotalLoss(
        focal_gamma=float(hyp.get("focal_gamma", 2.0)),
        focal_alpha=hyp.get("focal_alpha", None),
        tversky_alpha=float(hyp.get("tversky_alpha", 0.7)),
        tversky_beta=float(hyp.get("tversky_beta", 0.3)),
        tversky_smooth=float(hyp.get("tversky_smooth", 1.0)),
        da_weight=float(hyp.get("da_loss_weight", 1.0)),
        ll_weight=float(hyp.get("ll_loss_weight", 1.0)),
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

    epochs = int(hyp.get("epochs", 30))
    history = []

    for epoch in range(start_epoch, epochs):
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\n=== Epoch [{epoch + 1}/{epochs}] ===", flush=True)
        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            ema=ema,
            amp=use_amp,
            grad_clip=grad_clip,
        )
        scheduler.step()

        eval_model = ema.ema if ema is not None else model
        val_metrics = validate(
            model=eval_model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            amp=use_amp,
        )

        row = {"epoch": epoch + 1, "lr": lr_now, **train_metrics, **val_metrics}
        history.append(row)
        append_metrics_csv(csv_path, row)

        score = val_metrics["combined_score"]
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

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"lr={lr_now:.2e} "
            f"train_loss={train_metrics['train_loss']:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"DA_mIoU={val_metrics['da_miou']:.4f} "
            f"LL_IoU={val_metrics['ll_iou']:.4f} "
            f"score={score:.4f}"
        )

    return {"best_score": best_score, "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TwinLiteNet+ (multi-task)")
    parser.add_argument("--config", type=str, default="nano", help="Model name or YAML path")
    parser.add_argument("--data-root", type=str, default=None, help="BDD100K dataset root")
    parser.add_argument("--layout", type=str, default="twinlitenet_plus", help="Dataset layout")
    parser.add_argument("--save-dir", type=str, default="results/twinlitenet_plus", help="Output dir")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_workers": args.num_workers,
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
        task=None,
        hyp=hyp,
        batch_size=int(hyp.get("batch_size", 16)),
        num_workers=int(hyp.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        seed=int(hyp.get("seed", 42)),
    )

    save_dir = Path(args.save_dir) / model_name
    resume_path = Path(args.resume) if args.resume else None
    fit(model, train_loader, val_loader, hyp, save_dir, device, resume_path=resume_path)


if __name__ == "__main__":
    main()
