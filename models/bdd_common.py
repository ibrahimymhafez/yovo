"""Shared BDD100K dataset indexing and preprocessing utilities.

Used by both TwinLiteNet (``models/twinlitenet/DataSet.py``) and TwinLiteNet+
(``models/twinlitenet_plus/BDD100K.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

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
    foreground_threshold: int = 1,
) -> np.ndarray:
    """Convert a raw BDD100K mask into a 2-channel ``[2, H, W]`` target.

    Steps:
        1. If the mask has 3 channels, convert/slice to a single 2D channel.
        2. Resize to ``(width, height)`` using bilinear interpolation.
        3. Mark foreground pixels as ``value > foreground_threshold`` (default ``> 1``).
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
