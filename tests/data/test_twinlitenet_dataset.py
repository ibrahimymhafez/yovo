"""Synthetic unit tests for models/twinlitenet/DataSet.py (no real BDD100K)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from models.bdd_common import AugmentationConfig
from models.twinlitenet.DataSet import (
    DEFAULT_BATCH_SIZE,
    MyDataset,
    TwinLiteNetDataset,
    build_twinlitenet_dataloaders,
)


def _create_synthetic_twinlitenet_data(root: Path, split: str, count: int = 3) -> None:
    img_dir = root / "images" / split
    seg_dir = root / "segments" / split
    lane_dir = root / "lane" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    lane_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        img = np.zeros((72, 128, 3), dtype=np.uint8)
        img[:, :, 2] = 200  # red in BGR -> channel 0 in RGB
        da = np.zeros((72, 128), dtype=np.uint8)
        da[36:, 20:100] = 255
        ll = np.zeros((72, 128), dtype=np.uint8)
        ll[36:, 60:66] = 255

        cv2.imwrite(str(img_dir / f"sample_{i:03d}.jpg"), img)
        cv2.imwrite(str(seg_dir / f"sample_{i:03d}.png"), da)
        cv2.imwrite(str(lane_dir / f"sample_{i:03d}.png"), ll)


def test_default_batch_size_is_32() -> None:
    assert DEFAULT_BATCH_SIZE == 32
    assert MyDataset is TwinLiteNetDataset


def test_twinlitenet_dataset_item_format(tmp_path: Path) -> None:
    _create_synthetic_twinlitenet_data(tmp_path, "val", count=2)
    ds = TwinLiteNetDataset(split="val", root=tmp_path)

    assert len(ds) == 2
    path, image, (drivable, lane) = ds[0]

    assert isinstance(path, str) and path.endswith("sample_000.jpg")
    assert image.shape == (3, 360, 640)
    assert image.dtype == np.uint8
    # Red channel from BGR->RGB conversion should dominate.
    assert image[0].mean() > 150
    assert image[2].mean() < 50

    assert drivable.shape == (2, 360, 640) and drivable.dtype == np.float32
    assert lane.shape == (2, 360, 640) and lane.dtype == np.float32
    assert np.allclose(drivable[0] + drivable[1], 1.0)
    assert np.allclose(lane[0] + lane[1], 1.0)


def test_validation_never_augments(tmp_path: Path) -> None:
    _create_synthetic_twinlitenet_data(tmp_path, "val", count=1)
    aggressive = AugmentationConfig(
        affine_prob=1.0, hflip_prob=1.0, crop_prob=1.0, hsv_prob=1.0, blur_prob=1.0
    )
    ds_plain = TwinLiteNetDataset(split="val", root=tmp_path, augment=False)
    ds_forced = TwinLiteNetDataset(split="val", root=tmp_path, augment=True, aug_config=aggressive)

    assert ds_forced.augment is False
    _, img1, (da1, ll1) = ds_plain[0]
    _, img2, (da2, ll2) = ds_forced[0]
    assert np.array_equal(img1, img2)
    assert np.array_equal(da1, da2)
    assert np.array_equal(ll1, ll2)


def test_train_augmentation_runs_and_is_seeded(tmp_path: Path) -> None:
    _create_synthetic_twinlitenet_data(tmp_path, "train", count=1)
    cfg = AugmentationConfig(
        affine_prob=1.0, hflip_prob=0.5, crop_prob=1.0, hsv_prob=1.0, blur_prob=1.0
    )
    ds1 = TwinLiteNetDataset(split="train", root=tmp_path, aug_config=cfg, seed=123)
    ds2 = TwinLiteNetDataset(split="train", root=tmp_path, aug_config=cfg, seed=123)

    out1 = ds1[0]
    out2 = ds2[0]
    assert np.array_equal(out1[1], out2[1])
    assert np.array_equal(out1[2][0], out2[2][0])
    assert np.array_equal(out1[2][1], out2[2][1])


def test_build_dataloaders_if_torch_installed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _create_synthetic_twinlitenet_data(tmp_path, "train", count=4)
    _create_synthetic_twinlitenet_data(tmp_path, "val", count=2)
    train_loader, val_loader = build_twinlitenet_dataloaders(
        root=tmp_path, batch_size=2, num_workers=0, pin_memory=False
    )
    paths, images, (da, ll) = next(iter(train_loader))
    assert len(paths) == 2
    assert images.shape == (2, 3, 360, 640)
    assert da.shape == (2, 2, 360, 640)
    assert ll.shape == (2, 2, 360, 640)
    assert len(val_loader.dataset) == 2
