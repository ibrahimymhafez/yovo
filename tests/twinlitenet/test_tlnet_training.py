"""Unit and end-to-end smoke tests for TwinLiteNet training pipeline (Member 2)."""
import csv

import pytest
import torch
from torch.utils.data import DataLoader

from configs.twinlitenet.config import TrainConfig
from models.twinlitenet.loss import FocalLoss, TotalLoss, TverskyLoss
from models.twinlitenet.model import TwinLiteNet
from models.twinlitenet.train import SyntheticDrivingDataset, train
from models.twinlitenet.utils import (
    build_optimizer,
    load_checkpoint,
    poly_lr_scheduler,
    save_checkpoint,
    unpack_batch,
)
from models.twinlitenet.val import SegmentationConfusionMatrix, validate


def test_focal_loss_accepts_index_and_onehot_targets():
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 16, 16, requires_grad=True)
    target_idx = torch.randint(0, 2, (2, 16, 16))
    target_oh = torch.nn.functional.one_hot(target_idx, 2).permute(0, 3, 1, 2).float()

    crit = FocalLoss(alpha=0.25, gamma=2.0)
    loss_idx = crit(logits, target_idx)
    loss_oh = crit(logits, target_oh)

    assert torch.isfinite(loss_idx)
    assert torch.allclose(loss_idx, loss_oh, atol=1e-6)
    loss_idx.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_tversky_loss_matches_dice_when_alpha_beta_half():
    logits = torch.tensor(
        [[[[10.0, -10.0], [-10.0, 10.0]], [[-10.0, 10.0], [10.0, -10.0]]]]
    )
    target = torch.tensor([[[0, 1], [1, 0]]])
    loss_fn = TverskyLoss(alpha=0.5, beta=0.5, reduction="mean")
    loss = loss_fn(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() < 1e-4


def test_tversky_loss_penalizes_fn_vs_fp_differently():
    # Predict all background on a mask with foreground pixels -> pure FN on class 1.
    logits_all_bg = torch.zeros(1, 2, 4, 4)
    logits_all_bg[:, 0] = 5.0
    logits_all_bg[:, 1] = -5.0
    target_half = torch.zeros(1, 4, 4, dtype=torch.long)
    target_half[:, :2, :] = 1

    # Higher alpha penalizes FN more, so class-1 Tversky index drops when alpha grows.
    low_alpha = TverskyLoss(alpha=0.3, beta=0.7, reduction="none")(logits_all_bg, target_half)
    high_alpha = TverskyLoss(alpha=0.9, beta=0.1, reduction="none")(logits_all_bg, target_half)
    # Class 1 has TP ~= 0, FN > 0, FP ~= 0 -> both near 1.0, check finite & ordered.
    assert torch.isfinite(low_alpha).all()
    assert torch.isfinite(high_alpha).all()
    assert high_alpha[1] >= low_alpha[1] - 1e-5


def test_tversky_ignore_index():
    logits = torch.randn(1, 2, 8, 8)
    target = torch.full((1, 8, 8), 255, dtype=torch.long)
    target[:, :4, :] = 0
    target[:, 4:6, :] = 1
    loss = TverskyLoss(ignore_index=255)(logits, target)
    assert torch.isfinite(loss)


def test_focal_ignore_index():
    logits = torch.randn(1, 2, 8, 8)
    target = torch.full((1, 8, 8), 255, dtype=torch.long)
    loss = FocalLoss(ignore_index=255)(logits, target)
    assert loss.item() == 0.0


def test_total_loss_backward_with_twinlitenet():
    torch.manual_seed(0)
    model = TwinLiteNet().train()
    crit = TotalLoss()
    x = torch.randn(2, 3, 64, 96)
    da_t = torch.randint(0, 2, (2, 64, 96))
    ll_t = torch.randint(0, 2, (2, 64, 96))

    outputs = model(x)
    loss, parts = crit(outputs, (da_t, ll_t))
    assert torch.isfinite(loss)
    assert set(parts.keys()) == {
        "total",
        "focal",
        "tversky",
        "da_focal",
        "da_tversky",
        "ll_focal",
        "ll_tversky",
    }
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_poly_lr_scheduler_decays_monotonically():
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lrs = [poly_lr_scheduler(opt, 1e-3, e, max_epochs=10, power=0.9) for e in range(11)]
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[-1] == pytest.approx(0.0)
    assert all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1))


def test_unpack_batch_supports_multiple_formats():
    img = torch.zeros(2, 3, 8, 8)
    da = torch.zeros(2, 8, 8, dtype=torch.long)
    ll = torch.ones(2, 8, 8, dtype=torch.long)

    for batch in [
        (img, (da, ll)),
        (["a.jpg", "b.jpg"], img, (da, ll)),
        (img, da, ll),
        {"image": img, "da": da, "ll": ll},
        {"images": img, "drivable_area": da, "lane_line": ll},
    ]:
        x, (t_da, t_ll) = unpack_batch(batch)
        assert torch.equal(x, img)
        assert torch.equal(t_da, da)
        assert torch.equal(t_ll, ll)


def test_confusion_matrix_exact_iou():
    cm = SegmentationConfusionMatrix(num_classes=2)
    target = torch.tensor([[0, 0, 1, 1]])
    pred = torch.tensor([[0, 1, 1, 1]])
    cm.update(pred, target)
    # Class 0: TP=1, union=2 -> IoU=0.5; Class 1: TP=2, union=3 -> IoU=2/3.
    assert cm.class_iou(0) == pytest.approx(0.5)
    assert cm.class_iou(1) == pytest.approx(2.0 / 3.0)
    assert cm.miou() == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)


def test_checkpoint_round_trip(tmp_path):
    cfg = TrainConfig(max_epochs=5, batch_size=2, lr=5e-4)
    model = TwinLiteNet(p=1, q=1)
    opt = build_optimizer(model, cfg)
    ckpt_path = tmp_path / "test.pth"

    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        epoch=2,
        best_score=0.42,
        config=cfg.to_dict(),
        metrics={"da_miou": 0.5, "ll_iou": 0.34},
    )

    loaded_model = TwinLiteNet(p=1, q=1)
    loaded_opt = build_optimizer(loaded_model, cfg)
    state = load_checkpoint(ckpt_path, loaded_model, optimizer=loaded_opt)

    assert state["epoch"] == 2
    assert state["best_score"] == pytest.approx(0.42)
    for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
        assert torch.equal(p1, p2)


def test_validate_runs_on_synthetic_loader():
    ds = SyntheticDrivingDataset(size=4, height=64, width=96, seed=0)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    model = TwinLiteNet(p=1, q=1)
    crit = TotalLoss()
    metrics = validate(model, loader, crit, device=torch.device("cpu"), amp=False)
    assert 0.0 <= metrics["da_miou"] <= 1.0
    assert 0.0 <= metrics["ll_iou"] <= 1.0
    assert metrics["score"] == pytest.approx(0.5 * (metrics["da_miou"] + metrics["ll_iou"]))


def test_train_and_validate_accept_uint8_images(tmp_path):
    """Ensure uint8 images from TwinLiteNetDataset (0..255) work end-to-end."""
    ds = SyntheticDrivingDataset(size=4, height=64, width=96, seed=0)
    ds.images = (ds.images.clamp(-1, 1) * 127 + 127).to(torch.uint8)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    cfg = TrainConfig(
        img_height=64,
        img_width=96,
        model_p=1,
        model_q=1,
        max_epochs=1,
        batch_size=2,
        amp=False,
        device="cpu",
        save_dir=str(tmp_path / "uint8_run"),
    )
    summary = train(cfg, train_loader=loader, val_loader=loader)
    assert summary["epoch"] == 0
    assert summary["train_loss"] > 0.0


def test_train_smoke_and_resume(tmp_path):
    save_dir = tmp_path / "run"
    cfg = TrainConfig(
        img_height=64,
        img_width=96,
        model_p=1,
        model_q=1,
        max_epochs=2,
        batch_size=2,
        grad_accum_steps=2,
        lr=1e-3,
        amp=False,
        device="cpu",
        save_dir=str(save_dir),
        synthetic=True,
        synthetic_train_size=4,
        synthetic_val_size=2,
        seed=0,
    )
    summary = train(cfg)
    assert (save_dir / "best.pth").exists()
    assert (save_dir / "last.pth").exists()
    assert (save_dir / "history.csv").exists()
    assert summary["epoch"] == 1

    # Resume for 1 more epoch.
    cfg_resume = TrainConfig(
        img_height=64,
        img_width=96,
        model_p=1,
        model_q=1,
        max_epochs=3,
        batch_size=2,
        lr=1e-3,
        amp=False,
        device="cpu",
        save_dir=str(save_dir),
        resume=str(save_dir / "last.pth"),
        synthetic=True,
        synthetic_train_size=4,
        synthetic_val_size=2,
        seed=0,
    )
    resumed = train(cfg_resume)
    assert resumed["epoch"] == 2

    with (save_dir / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
