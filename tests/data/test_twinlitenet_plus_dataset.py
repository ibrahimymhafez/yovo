"""Synthetic unit tests for models/twinlitenet_plus/BDD100K.py (no real BDD100K)."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest


def _load_bdd100k_module():
    """Import BDD100K.py directly when torch is absent (since package __init__ imports torch)."""
    try:
        import models.twinlitenet_plus.BDD100K as mod

        return mod
    except ModuleNotFoundError:
        module_path = Path(__file__).resolve().parents[2] / "models" / "twinlitenet_plus" / "BDD100K.py"
        spec = importlib.util.spec_from_file_location("bdd100k_standalone", module_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


_BDD = _load_bdd100k_module()
DEFAULT_BATCH_SIZE = _BDD.DEFAULT_BATCH_SIZE
LETTERBOX_COLOR = _BDD.LETTERBOX_COLOR
LETTERBOX_PAD_BOTTOM = _BDD.LETTERBOX_PAD_BOTTOM
LETTERBOX_PAD_TOP = _BDD.LETTERBOX_PAD_TOP
TwinLiteNetPlusDataset = _BDD.TwinLiteNetPlusDataset
aug_config_from_hyp = _BDD.aug_config_from_hyp
build_twinlitenet_plus_dataloaders = _BDD.build_twinlitenet_plus_dataloaders


def _create_synthetic_plus_data(
    root: Path,
    split: str,
    count: int = 2,
    create_da: bool = True,
    create_ll: bool = True,
) -> None:
    img_dir = root / "images" / split
    da_dir = root / "drivable_area_annotations" / split
    ll_dir = root / "lane_line_annotations" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    if create_da:
        da_dir.mkdir(parents=True, exist_ok=True)
    if create_ll:
        ll_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        img = np.full((72, 128, 3), 200, dtype=np.uint8)
        da = np.zeros((72, 128), dtype=np.uint8)
        da[36:, 20:100] = 255
        ll = np.zeros((72, 128), dtype=np.uint8)
        ll[36:, 60:66] = 255

        cv2.imwrite(str(img_dir / f"frame_{i:03d}.jpg"), img)
        if create_da:
            cv2.imwrite(str(da_dir / f"frame_{i:03d}.png"), da)
        if create_ll:
            cv2.imwrite(str(ll_dir / f"frame_{i:03d}.png"), ll)


def test_default_batch_size_is_16() -> None:
    assert DEFAULT_BATCH_SIZE == 16


def test_aug_config_from_hyp_mapping() -> None:
    hyp = {
        "degrees": 5.0,
        "translate": 0.2,
        "scale": 0.3,
        "shear": 2.0,
        "fliplr": 0.7,
        "hsv_h": 0.02,
        "hsv_s": 0.5,
        "hsv_v": 0.3,
        "blur_prob": 0.25,
    }
    cfg = aug_config_from_hyp(hyp)
    assert cfg.degrees == 5.0
    assert cfg.translate == 0.2
    assert cfg.scale == 0.3
    assert cfg.shear == 2.0
    assert cfg.hflip_prob == 0.7
    assert cfg.h_gain == 0.02
    assert cfg.s_gain == 0.5
    assert cfg.v_gain == 0.3
    assert cfg.blur_prob == 0.25


def test_multitask_letterbox_and_target_shapes(tmp_path: Path) -> None:
    _create_synthetic_plus_data(tmp_path, "val", count=2)
    ds = TwinLiteNetPlusDataset(split="val", root=tmp_path)

    path, image, (drivable, lane) = ds[0]
    assert path.endswith("frame_000.jpg")
    assert image.shape == (3, 384, 640)
    assert image.dtype == np.uint8

    # Verify 12 px letterbox padding top and bottom with border color (114, 114, 114).
    assert np.all(image[:, :LETTERBOX_PAD_TOP, :] == LETTERBOX_COLOR[0])
    assert np.all(image[:, -LETTERBOX_PAD_BOTTOM:, :] == LETTERBOX_COLOR[0])
    # Center frame content should be close to 200 (not 114).
    assert image[:, LETTERBOX_PAD_TOP:-LETTERBOX_PAD_BOTTOM, :].mean() > 180

    assert drivable.shape == (2, 360, 640) and drivable.dtype == np.float32
    assert lane.shape == (2, 360, 640) and lane.dtype == np.float32


@pytest.mark.parametrize("task,create_da,create_ll", [("DA", True, False), ("LL", False, True)])
def test_singletask_only_requires_its_mask(
    tmp_path: Path, task: str, create_da: bool, create_ll: bool
) -> None:
    _create_synthetic_plus_data(tmp_path, "val", count=1, create_da=create_da, create_ll=create_ll)
    ds = TwinLiteNetPlusDataset(split="val", root=tmp_path, task=task)
    path, image, target = ds[0]

    assert path.endswith("frame_000.jpg")
    assert image.shape == (3, 384, 640)
    assert target.shape == (2, 360, 640)


def test_validation_ignores_augment_flag(tmp_path: Path) -> None:
    _create_synthetic_plus_data(tmp_path, "val", count=1)
    hyp = {"affine_prob": 1.0, "fliplr": 1.0, "crop_prob": 1.0, "hsv_prob": 1.0, "blur_prob": 1.0}
    ds1 = TwinLiteNetPlusDataset(split="val", root=tmp_path, augment=False)
    ds2 = TwinLiteNetPlusDataset(split="val", root=tmp_path, hyp=hyp, augment=True)
    assert ds2.augment is False
    assert np.array_equal(ds1[0][1], ds2[0][1])


def test_build_dataloaders_if_torch_installed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _create_synthetic_plus_data(tmp_path, "train", count=4)
    _create_synthetic_plus_data(tmp_path, "val", count=2)
    train_loader, val_loader = build_twinlitenet_plus_dataloaders(
        root=tmp_path, batch_size=2, num_workers=0, pin_memory=False
    )
    paths, images, (da, ll) = next(iter(train_loader))
    assert len(paths) == 2
    assert images.shape == (2, 3, 384, 640)
    assert da.shape == (2, 2, 360, 640)
    assert ll.shape == (2, 2, 360, 640)
    assert len(val_loader.dataset) == 2
