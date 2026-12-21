"""Synthetic unit tests for models/bdd_common.py (no real BDD100K required)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from models.bdd_common import (
    BDD100K_ROOT_ENV,
    DEFAULT_BDD100K_ROOT,
    AugmentationConfig,
    apply_affine,
    apply_augmentations,
    apply_gaussian_blur,
    apply_horizontal_flip,
    apply_hsv_jitter,
    apply_random_crop,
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


def test_mask_to_target_merges_bdd100k_drivable_ids() -> None:
    mask = np.zeros((36, 64), dtype=np.uint8)
    mask[10:20, :] = 1  # direct drivable
    mask[20:30, :] = 2  # alternative drivable

    target = mask_to_target(mask, width=64, height=36)
    assert target.shape == (2, 36, 64)
    assert target.dtype == np.float32
    assert (target[1, 10:30, :] == 1.0).all()
    assert (target[1, :10, :] == 0.0).all()
    assert (target[0] + target[1] == 1.0).all()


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
    # BDD100K drivable IDs: 0 = background, 1 = direct drivable, 2 = alternative drivable.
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
    # Left quarter (0) stays background; 1, 2, and 255 are foreground.
    assert target[1, 180, 50] == 0.0
    assert target[1, 180, 200] == 1.0
    assert target[1, 180, 400] == 1.0
    assert target[1, 180, 580] == 1.0

    # Explicit foreground_threshold=1 still excludes value 1 when requested.
    strict = mask_to_target(mask, foreground_threshold=1)
    assert strict[1, 180, 200] == 0.0
    assert strict[1, 180, 400] == 1.0


def test_read_mask_roundtrip(tmp_path: Path) -> None:
    mask_path = tmp_path / "m.png"
    raw = np.zeros((20, 40), dtype=np.uint8)
    raw[5:15, 10:30] = 255
    cv2.imwrite(str(mask_path), raw)

    loaded = read_mask(mask_path)
    assert loaded.shape == (20, 40)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, raw)


def _make_sample_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic image + asymmetric drivable/lane masks."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :100, 0] = 200
    img[20:80, 30:140, 1] = 180
    img[50:, 120:, 2] = 220

    da = np.zeros((100, 200), dtype=np.uint8)
    da[50:90, 20:90] = 255
    ll = np.zeros((100, 200), dtype=np.uint8)
    ll[40:95, 130:140] = 255
    return img, da, ll


def test_apply_horizontal_flip_consistency() -> None:
    img, da, ll = _make_sample_pair()
    f_img, (f_da, f_ll) = apply_horizontal_flip(img, [da, ll])

    assert f_img.shape == img.shape
    assert np.array_equal(f_img, img[:, ::-1])
    assert np.array_equal(f_da, da[:, ::-1])
    assert np.array_equal(f_ll, ll[:, ::-1])


def test_apply_affine_consistency_and_binary_masks() -> None:
    img, da, ll = _make_sample_pair()
    # Encode the mask into channel 0 so we can verify image and mask stay aligned.
    probe = np.stack([da, da, da], axis=-1)
    aug_probe, (aug_da, aug_ll) = apply_affine(
        probe,
        [da, ll],
        degrees=10.0,
        translate=0.1,
        scale=0.25,
        border_value=(0, 0, 0),
        rng=np.random.default_rng(42),
    )

    assert aug_probe.shape == probe.shape
    assert aug_da.shape == da.shape
    assert set(np.unique(aug_da)).issubset({0, 255})
    assert set(np.unique(aug_ll)).issubset({0, 255})
    # Image and mask foregrounds should have very high overlap after the same transform.
    img_fg = aug_probe[:, :, 0] > 127
    mask_fg = aug_da > 127
    iou = (img_fg & mask_fg).sum() / max(1, (img_fg | mask_fg).sum())
    assert iou > 0.95


def test_apply_random_crop_consistency_and_shape() -> None:
    img, da, ll = _make_sample_pair()
    aug_img, (aug_da, aug_ll) = apply_random_crop(
        img, [da, ll], min_ratio=0.8, rng=np.random.default_rng(7)
    )
    assert aug_img.shape == img.shape
    assert aug_da.shape == da.shape
    assert aug_ll.shape == ll.shape
    assert set(np.unique(aug_da)).issubset({0, 255})
    assert set(np.unique(aug_ll)).issubset({0, 255})


def test_hsv_and_blur_modify_image_only() -> None:
    img, da, ll = _make_sample_pair()
    da_copy, ll_copy = da.copy(), ll.copy()

    hsv_img = apply_hsv_jitter(img, rng=np.random.default_rng(123))
    blur_img = apply_gaussian_blur(img, rng=np.random.default_rng(123))

    assert hsv_img.shape == img.shape and hsv_img.dtype == np.uint8
    assert blur_img.shape == img.shape and blur_img.dtype == np.uint8
    assert not np.array_equal(hsv_img, img)
    assert not np.array_equal(blur_img, img)

    # Full pipeline with only photometric transforms leaves masks identical.
    photo_only = AugmentationConfig(
        affine_prob=0.0, hflip_prob=0.0, crop_prob=0.0, hsv_prob=1.0, blur_prob=1.0
    )
    aug_img, (aug_da, aug_ll) = apply_augmentations(
        img, [da, ll], config=photo_only, rng=np.random.default_rng(99)
    )
    assert not np.array_equal(aug_img, img)
    assert np.array_equal(aug_da, da_copy)
    assert np.array_equal(aug_ll, ll_copy)


def test_apply_augmentations_deterministic_with_seed() -> None:
    img, da, ll = _make_sample_pair()
    cfg = AugmentationConfig(
        affine_prob=1.0, hflip_prob=0.5, crop_prob=1.0, hsv_prob=1.0, blur_prob=1.0
    )
    out1 = apply_augmentations(img, [da, ll], config=cfg, rng=np.random.default_rng(2026))
    out2 = apply_augmentations(img, [da, ll], config=cfg, rng=np.random.default_rng(2026))

    assert np.array_equal(out1[0], out2[0])
    assert np.array_equal(out1[1][0], out2[1][0])
    assert np.array_equal(out1[1][1], out2[1][1])
