"""Synthetic unit tests for models/bdd_common.py (no real BDD100K required)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from models.bdd_common import (
    BDD100K_ROOT_ENV,
    DEFAULT_BDD100K_ROOT,
    get_bdd100k_root,
    index_bdd100k_split,
    mask_to_target,
    read_mask,
)


def _write_synthetic_split(
    root: Path,
    layout: str,
    split: str,
    stems: list[str],
    skip_da: set[str] | None = None,
    skip_ll: set[str] | None = None,
) -> None:
    if layout == "twinlitenet_plus":
        da_name, ll_name = "drivable_area_annotations", "lane_line_annotations"
    else:
        da_name, ll_name = "segments", "lane"

    img_dir = root / "images" / split
    da_dir = root / da_name / split
    ll_dir = root / ll_name / split
    img_dir.mkdir(parents=True, exist_ok=True)
    da_dir.mkdir(parents=True, exist_ok=True)
    ll_dir.mkdir(parents=True, exist_ok=True)

    img = np.zeros((36, 64, 3), dtype=np.uint8)
    mask = np.zeros((36, 64), dtype=np.uint8)
    mask[18:, 16:48] = 255

    for stem in stems:
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
        if not skip_da or stem not in skip_da:
            cv2.imwrite(str(da_dir / f"{stem}.png"), mask)
        if not skip_ll or stem not in skip_ll:
            cv2.imwrite(str(ll_dir / f"{stem}.png"), mask)


def test_get_bdd100k_root_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(BDD100K_ROOT_ENV, raising=False)
    assert get_bdd100k_root() == DEFAULT_BDD100K_ROOT

    env_dir = tmp_path / "env_bdd"
    monkeypatch.setenv(BDD100K_ROOT_ENV, str(env_dir))
    assert get_bdd100k_root() == env_dir

    explicit_dir = tmp_path / "explicit_bdd"
    assert get_bdd100k_root(explicit_dir) == explicit_dir


@pytest.mark.parametrize("layout", ["twinlitenet_plus", "twinlitenet"])
def test_index_bdd100k_split_valid(tmp_path: Path, layout: str) -> None:
    _write_synthetic_split(tmp_path, layout, "train", ["0002", "0001"])
    samples = index_bdd100k_split(split="train", root=tmp_path, layout=layout)

    assert len(samples) == 2
    assert [s.image_path.stem for s in samples] == ["0001", "0002"]
    assert samples[0].drivable_mask_path.is_file()
    assert samples[0].lane_mask_path.is_file()


def test_index_bdd100k_split_missing_masks_raises(tmp_path: Path) -> None:
    _write_synthetic_split(
        tmp_path,
        "twinlitenet_plus",
        "val",
        ["a", "b"],
        skip_da={"a"},
        skip_ll={"b"},
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        index_bdd100k_split(split="val", root=tmp_path, layout="twinlitenet_plus")

    msg = str(exc_info.value)
    assert "drivable mask for 'a.jpg'" in msg
    assert "lane mask for 'b.jpg'" in msg


def test_index_bdd100k_split_invalid_args(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        index_bdd100k_split(split="test", root=tmp_path)
    with pytest.raises(ValueError):
        index_bdd100k_split(split="train", root=tmp_path, layout="unknown")


def test_index_bdd100k_split_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="images directory not found"):
        index_bdd100k_split(split="train", root=tmp_path)


def test_mask_to_target_shape_and_threshold() -> None:
    # Synthetic mask with values 0, 1 (background), and 2, 255 (foreground).
    mask = np.zeros((72, 128), dtype=np.uint8)
    mask[:, :32] = 0
    mask[:, 32:64] = 1
    mask[:, 64:96] = 2
    mask[:, 96:] = 255

    target = mask_to_target(mask)
    assert target.shape == (2, 360, 640)
    assert target.dtype == np.float32
    assert set(np.unique(target)).issubset({0.0, 1.0})
    # Background + foreground must sum to 1 everywhere.
    assert np.allclose(target[0] + target[1], 1.0)
    # Left quarter (0) and second quarter (1) stay background far from transition.
    assert target[1, 180, 50] == 0.0
    assert target[1, 180, 200] == 0.0
    # Third quarter (2) and right quarter (255) are foreground.
    assert target[1, 180, 400] == 1.0
    assert target[1, 180, 580] == 1.0


def test_read_mask_roundtrip(tmp_path: Path) -> None:
    mask_path = tmp_path / "m.png"
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[5:15, 10:30] = 255
    cv2.imwrite(str(mask_path), raw)

    loaded = read_mask(mask_path)
    assert loaded.shape == (20, 40)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, raw)
