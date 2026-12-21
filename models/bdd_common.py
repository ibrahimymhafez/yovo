"""Shared BDD100K dataset indexing and preprocessing utilities.

Used by both TwinLiteNet (``models/twinlitenet/DataSet.py``) and TwinLiteNet+
(``models/twinlitenet_plus/BDD100K.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

DEFAULT_BDD100K_ROOT = Path("data") / "bdd100k"
BDD100K_ROOT_ENV = "BDD100K_ROOT"

TARGET_WIDTH = 640
TARGET_HEIGHT = 360

IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MASK_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")

# Supported on-disk annotation directory layouts.
LAYOUT_DIRS: Dict[str, Tuple[str, str, str]] = {
    "twinlitenet_plus": (
        "images",
        "drivable_area_annotations",
        "lane_line_annotations",
    ),
    "twinlitenet": (
        "images",
        "segments",
        "lane",
    ),
}


@dataclass(frozen=True)
class BDDSample:
    """Paths for a single BDD100K image and its segmentation masks."""

    image_path: Path
    drivable_mask_path: Path
    lane_mask_path: Path


def get_bdd100k_root(root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the BDD100K root directory.

    Priority:
        1. Explicit ``root`` argument (when not ``None``)
        2. ``BDD100K_ROOT`` environment variable
        3. Default ``data/bdd100k``
    """
    if root is not None:
        return Path(root)
    env_root = os.environ.get(BDD100K_ROOT_ENV)
    if env_root:
        return Path(env_root)
    return DEFAULT_BDD100K_ROOT


def _resolve_layout(layout: str) -> Tuple[str, str, str]:
    key = layout.lower()
    if key not in LAYOUT_DIRS:
        valid = ", ".join(sorted(LAYOUT_DIRS))
        raise ValueError(f"Unknown BDD100K layout {layout!r}; expected one of: {valid}")
    return LAYOUT_DIRS[key]


def _find_mask_file(mask_dir: Path, stem: str) -> Optional[Path]:
    for ext in MASK_EXTENSIONS:
        candidate = mask_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def index_bdd100k_split(
    split: str = "train",
    root: Optional[Union[str, Path]] = None,
    layout: str = "twinlitenet_plus",
    require_drivable: bool = True,
    require_lane: bool = True,
) -> List[BDDSample]:
    """Index BDD100K image/mask pairs for a dataset split.

    Args:
        split: Dataset split name (``"train"`` or ``"val"``).
        root: Optional dataset root override; otherwise uses ``BDD100K_ROOT``
            or ``data/bdd100k``.
        layout: Directory layout name: ``"twinlitenet_plus"``
            (``drivable_area_annotations/``, ``lane_line_annotations/``) or
            ``"twinlitenet"`` (``segments/``, ``lane/``).
        require_drivable: Raise ``FileNotFoundError`` if a drivable-area mask
            is missing.
        require_lane: Raise ``FileNotFoundError`` if a lane-line mask is missing.

    Returns:
        Sorted list of :class:`BDDSample` entries.

    Raises:
        ValueError: If ``split`` or ``layout`` is invalid.
        FileNotFoundError: If required directories or mask files are missing.
    """
    if split not in ("train", "val"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'val'.")

    base_dir = get_bdd100k_root(root)
    img_dirname, da_dirname, ll_dirname = _resolve_layout(layout)

    images_dir = base_dir / img_dirname / split
    da_dir = base_dir / da_dirname / split
    ll_dir = base_dir / ll_dirname / split

    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"BDD100K images directory not found: {images_dir} "
            f"(set {BDD100K_ROOT_ENV} or place the dataset under {DEFAULT_BDD100K_ROOT})."
        )
    if require_drivable and not da_dir.is_dir():
        raise FileNotFoundError(
            f"BDD100K drivable-area mask directory not found for layout={layout!r}: {da_dir}"
        )
    if require_lane and not ll_dir.is_dir():
        raise FileNotFoundError(
            f"BDD100K lane-line mask directory not found for layout={layout!r}: {ll_dir}"
        )

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files found in BDD100K directory: {images_dir}")

    samples: List[BDDSample] = []
    missing_errors: List[str] = []

    for img_path in image_paths:
        stem = img_path.stem
        da_path = _find_mask_file(da_dir, stem) if require_drivable else (da_dir / f"{stem}.png")
        ll_path = _find_mask_file(ll_dir, stem) if require_lane else (ll_dir / f"{stem}.png")

        if require_drivable and da_path is None:
            missing_errors.append(
                f"drivable mask for '{img_path.name}' (expected under {da_dir / (stem + '.png')})"
            )
        if require_lane and ll_path is None:
            missing_errors.append(
                f"lane mask for '{img_path.name}' (expected under {ll_dir / (stem + '.png')})"
            )

        if (not require_drivable or da_path is not None) and (not require_lane or ll_path is not None):
            samples.append(
                BDDSample(
                    image_path=img_path,
                    drivable_mask_path=da_path if da_path is not None else da_dir / f"{stem}.png",
                    lane_mask_path=ll_path if ll_path is not None else ll_dir / f"{stem}.png",
                )
            )

    if missing_errors:
        preview = "\n  - ".join(missing_errors[:10])
        extra = ""
        if len(missing_errors) > 10:
            extra = f"\n  ... and {len(missing_errors) - 10} more missing mask(s)."
        raise FileNotFoundError(
            f"Missing {len(missing_errors)} mask file(s) in split='{split}' "
            f"(layout='{layout}'):\n  - {preview}{extra}"
        )

    return samples


def read_mask(mask_path: Union[str, Path]) -> np.ndarray:
    """Read a segmentation mask image as a 2D ``uint8`` grayscale array."""
    path = Path(mask_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask file not found: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to decode mask image: {path}")
    return mask


def mask_to_target(
    mask: np.ndarray,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    foreground_threshold: int = 0,
) -> np.ndarray:
    """Convert a raw BDD100K mask into a 2-channel ``[2, H, W]`` target.

    Steps:
        1. If the mask has 3 channels, convert/slice to a single 2D channel.
        2. Resize to ``(width, height)`` using bilinear interpolation.
        3. Mark foreground pixels as ``value > foreground_threshold`` (default ``> 0``,
           which merges BDD100K drivable IDs ``1`` = direct and ``2`` = alternative
           into foreground while keeping ``{0, 255}`` binary masks working too).
        4. Return ``float32`` array of shape ``(2, height, width)`` with
           channel 0 = background and channel 1 = foreground.
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    elif mask.ndim != 2:
        raise ValueError(f"Expected 2D or 3D mask array, got shape {mask.shape}")

    if mask.shape[1] != width or mask.shape[0] != height:
        resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = mask

    fg = (resized > foreground_threshold).astype(np.float32)
    bg = 1.0 - fg
    return np.stack([bg, fg], axis=0)


# ---------------------------------------------------------------------------
# Augmentations (geometric: image + masks; photometric: image only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AugmentationConfig:
    """Hyperparameters controlling training-time data augmentations.

    Defaults match the YOLOv5/YOLOP-derived reference pipelines used by
    TwinLiteNet and TwinLiteNet+.
    """

    # Geometric (applied identically to image and masks)
    affine_prob: float = 0.5
    degrees: float = 10.0
    translate: float = 0.1
    scale: float = 0.25
    shear: float = 0.0
    hflip_prob: float = 0.5
    crop_prob: float = 0.5
    crop_min_ratio: float = 0.8

    # Photometric (applied to image only)
    hsv_prob: float = 0.5
    h_gain: float = 0.015
    s_gain: float = 0.7
    v_gain: float = 0.4
    blur_prob: float = 0.1
    blur_kernel_choices: Tuple[int, ...] = (3, 5)


def _ensure_rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def apply_affine(
    image: np.ndarray,
    masks: Sequence[np.ndarray],
    degrees: float = 10.0,
    translate: float = 0.1,
    scale: float = 0.25,
    shear: float = 0.0,
    border_value: Tuple[int, int, int] = (114, 114, 114),
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Apply the same random affine transform to ``image`` and every mask.

    Uses bilinear interpolation for the image and nearest-neighbor interpolation
    for masks so label values are preserved cleanly.
    """
    gen = _ensure_rng(rng)
    height, width = image.shape[:2]

    # Center -> scale/rotate -> shear -> translate -> recenter
    c_mat = np.eye(3, dtype=np.float64)
    c_mat[0, 2] = -width / 2.0
    c_mat[1, 2] = -height / 2.0

    angle = float(gen.uniform(-degrees, degrees))
    s_factor = float(gen.uniform(1.0 - scale, 1.0 + scale))
    r_mat = np.eye(3, dtype=np.float64)
    r_mat[:2] = cv2.getRotationMatrix2D(center=(0.0, 0.0), angle=angle, scale=s_factor)

    sh_mat = np.eye(3, dtype=np.float64)
    if shear != 0.0:
        sh_mat[0, 1] = np.tan(np.deg2rad(float(gen.uniform(-shear, shear))))
        sh_mat[1, 0] = np.tan(np.deg2rad(float(gen.uniform(-shear, shear))))

    t_mat = np.eye(3, dtype=np.float64)
    t_mat[0, 2] = float(gen.uniform(0.5 - translate, 0.5 + translate)) * width
    t_mat[1, 2] = float(gen.uniform(0.5 - translate, 0.5 + translate)) * height

    matrix = (t_mat @ sh_mat @ r_mat @ c_mat)[:2]

    aug_img = cv2.warpAffine(
        image,
        matrix,
        dsize=(width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    aug_masks = [
        cv2.warpAffine(
            mask,
            matrix,
            dsize=(width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        for mask in masks
    ]
    return aug_img, aug_masks


def apply_horizontal_flip(
    image: np.ndarray,
    masks: Sequence[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Flip ``image`` and every mask horizontally."""
    return np.ascontiguousarray(image[:, ::-1]), [np.ascontiguousarray(m[:, ::-1]) for m in masks]


def apply_random_crop(
    image: np.ndarray,
    masks: Sequence[np.ndarray],
    min_ratio: float = 0.8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Crop the same random rectangle from ``image`` and masks, then resize back."""
    if not (0.0 < min_ratio <= 1.0):
        raise ValueError(f"min_ratio must be in (0, 1], got {min_ratio}")

    gen = _ensure_rng(rng)
    height, width = image.shape[:2]
    crop_ratio = float(gen.uniform(min_ratio, 1.0))
    crop_h = max(1, int(round(height * crop_ratio)))
    crop_w = max(1, int(round(width * crop_ratio)))

    top = int(gen.integers(0, height - crop_h + 1)) if crop_h < height else 0
    left = int(gen.integers(0, width - crop_w + 1)) if crop_w < width else 0

    cropped_img = image[top : top + crop_h, left : left + crop_w]
    aug_img = cv2.resize(cropped_img, (width, height), interpolation=cv2.INTER_LINEAR)

    aug_masks = [
        cv2.resize(
            m[top : top + crop_h, left : left + crop_w],
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        for m in masks
    ]
    return aug_img, aug_masks


def apply_hsv_jitter(
    image: np.ndarray,
    h_gain: float = 0.015,
    s_gain: float = 0.7,
    v_gain: float = 0.4,
    rng: Optional[np.random.Generator] = None,
    color_order: str = "RGB",
) -> np.ndarray:
    """Apply YOLOv5-style HSV gain jitter to ``image`` only (uint8)."""
    if h_gain == 0.0 and s_gain == 0.0 and v_gain == 0.0:
        return image

    gen = _ensure_rng(rng)
    gains = gen.uniform(-1.0, 1.0, 3) * np.array([h_gain, s_gain, v_gain], dtype=np.float64) + 1.0

    order = color_order.upper()
    if order == "RGB":
        to_hsv, from_hsv = cv2.COLOR_RGB2HSV, cv2.COLOR_HSV2RGB
    elif order == "BGR":
        to_hsv, from_hsv = cv2.COLOR_BGR2HSV, cv2.COLOR_HSV2BGR
    else:
        raise ValueError(f"Unsupported color_order {color_order!r}; expected 'RGB' or 'BGR'.")

    hue, sat, val = cv2.split(cv2.cvtColor(image, to_hsv))
    x = np.arange(0, 256, dtype=gains.dtype)
    lut_hue = ((x * gains[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * gains[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * gains[2], 0, 255).astype(np.uint8)

    hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(hsv, from_hsv)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_choices: Tuple[int, ...] = (3, 5),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply random Gaussian blur to ``image`` only."""
    gen = _ensure_rng(rng)
    k = int(gen.choice(kernel_choices))
    if k % 2 == 0 or k < 1:
        raise ValueError(f"Blur kernel size must be a positive odd integer, got {k}")
    return cv2.GaussianBlur(image, (k, k), 0)


def apply_augmentations(
    image: np.ndarray,
    masks: Sequence[np.ndarray],
    config: Optional[AugmentationConfig] = None,
    rng: Optional[np.random.Generator] = None,
    color_order: str = "RGB",
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Run the full training augmentation pipeline on ``image`` and ``masks``.

    Geometric transforms (affine, horizontal flip, random crop) are applied
    identically to ``image`` and all masks. Photometric transforms (HSV jitter,
    Gaussian blur) are applied to ``image`` only.
    """
    cfg = config if config is not None else AugmentationConfig()
    gen = _ensure_rng(rng)

    aug_img = image
    aug_masks = list(masks)

    if gen.random() < cfg.affine_prob:
        aug_img, aug_masks = apply_affine(
            aug_img,
            aug_masks,
            degrees=cfg.degrees,
            translate=cfg.translate,
            scale=cfg.scale,
            shear=cfg.shear,
            rng=gen,
        )

    if gen.random() < cfg.hflip_prob:
        aug_img, aug_masks = apply_horizontal_flip(aug_img, aug_masks)

    if gen.random() < cfg.crop_prob:
        aug_img, aug_masks = apply_random_crop(
            aug_img,
            aug_masks,
            min_ratio=cfg.crop_min_ratio,
            rng=gen,
        )

    if gen.random() < cfg.hsv_prob:
        aug_img = apply_hsv_jitter(
            aug_img,
            h_gain=cfg.h_gain,
            s_gain=cfg.s_gain,
            v_gain=cfg.v_gain,
            rng=gen,
            color_order=color_order,
        )

    if gen.random() < cfg.blur_prob:
        aug_img = apply_gaussian_blur(
            aug_img,
            kernel_choices=cfg.blur_kernel_choices,
            rng=gen,
        )

    return aug_img, aug_masks
