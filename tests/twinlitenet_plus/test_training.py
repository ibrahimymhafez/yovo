"""Unit tests for the TwinLiteNet+ training pipeline."""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from models.twinlitenet_plus.loss import SingleTaskLoss, TotalLoss, crop_letterbox
from models.twinlitenet_plus.model import TwinLiteNetPlus
from models.twinlitenet_plus.train import fit
from models.twinlitenet_plus.train_singletask import fit_singletask
from models.twinlitenet_plus.utils import (
    ModelEMA,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    load_hyperparameters,
    save_checkpoint,
)


class _DummyMultiTaskDataset(Dataset):
    """Matches TwinLiteNetPlusDataset output: (path, uint8 3x72x64, (2x48x64, 2x48x64))."""

    def __init__(self, n: int = 4):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        img = torch.randint(0, 256, (3, 72, 64), dtype=torch.uint8)
        da = torch.zeros((2, 48, 64), dtype=torch.float32)
        da[0, :24, :] = 1.0
        da[1, 24:, :] = 1.0
        ll = torch.zeros((2, 48, 64), dtype=torch.float32)
        ll[0] = 1.0
        ll[0, :, 30:34] = 0.0
        ll[1, :, 30:34] = 1.0
        return f"img_{idx}.jpg", img, (da, ll)


class _DummySingleTaskDataset(Dataset):
    def __init__(self, n: int = 4):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        img = torch.randint(0, 256, (3, 72, 64), dtype=torch.uint8)
        mask = torch.zeros((2, 48, 64), dtype=torch.float32)
        mask[0, :24, :] = 1.0
        mask[1, 24:, :] = 1.0
        return f"img_{idx}.jpg", img, mask


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_load_hyperparameters(name):
    hyp = load_hyperparameters(name)
    assert hyp["model"] == name
    assert hyp["epochs"] == 100
    assert hyp["ema"] is True


def test_crop_letterbox_and_loss():
    logits = torch.randn(2, 2, 72, 64, requires_grad=True)
    cropped = crop_letterbox(logits, pad_top=12, pad_bottom=12)
    assert cropped.shape == (2, 2, 48, 64)

    targets = torch.zeros(2, 2, 48, 64)
    targets[:, 0] = 1.0
    criterion = TotalLoss()
    loss, parts = criterion((logits, logits), (targets, targets))
    assert torch.isfinite(loss)
    assert "da_focal" in parts and "ll_tversky" in parts
    loss.backward()
    assert logits.grad is not None


def test_multitask_fit_and_resume(tmp_path: Path):
    hyp = load_hyperparameters("nano", overrides={"epochs": 2, "batch_size": 2, "amp": False})
    model = TwinLiteNetPlus("nano")
    loader = DataLoader(_DummyMultiTaskDataset(4), batch_size=2)
    out = fit(model, loader, loader, hyp, tmp_path / "run", torch.device("cpu"))

    assert len(out["history"]) == 2
    assert (tmp_path / "run" / "last.pth").exists()
    assert (tmp_path / "run" / "best.pth").exists()
    assert (tmp_path / "run" / "metrics.csv").exists()

    # Verify resume loads cleanly
    hyp2 = load_hyperparameters("nano", overrides={"epochs": 3, "batch_size": 2, "amp": False})
    out2 = fit(
        TwinLiteNetPlus("nano"),
        loader,
        loader,
        hyp2,
        tmp_path / "run",
        torch.device("cpu"),
        resume_path=tmp_path / "run" / "last.pth",
    )
    assert len(out2["history"]) == 1


def test_singletask_fit(tmp_path: Path):
    hyp = load_hyperparameters("nano", overrides={"epochs": 1, "batch_size": 2, "amp": False})
    model = TwinLiteNetPlus("nano")
    loader = DataLoader(_DummySingleTaskDataset(4), batch_size=2)
    out = fit_singletask(model, loader, loader, hyp, "DA", tmp_path / "da", torch.device("cpu"))
    assert len(out["history"]) == 1
    assert (tmp_path / "da" / "best.pth").exists()

