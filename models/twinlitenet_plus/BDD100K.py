"""BDD100K dataset and DataLoader builders for TwinLiteNet+.

Reference: https://github.com/chequanghuy/TwinLiteNetPlus (BDD100K.py)

Images are resized to 640x360 and letterboxed to 640x384 (12 px padding top
and bottom). Segmentation targets remain 640x360 as ``[2, 360, 640]`` arrays
(channel 0 = background, channel 1 = foreground).

Supports:
    - Multi-task (``task=None`` / ``"multi"``): ``(path, image, (drivable, lane))``
    - Single-task drivable area (``task="DA"``): ``(path, image, drivable)``
    - Single-task lane line (``task="LL"``): ``(path, image, lane)``
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import cv2
import numpy as np

cv2.setNumThreads(0)

from models.bdd_common import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    AugmentationConfig,
    BDDSample,
    apply_augmentations,
    index_bdd100k_split,
    mask_to_target,
    read_mask,
)

INPUT_WIDTH = 640
INPUT_HEIGHT = 384
LETTERBOX_PAD_TOP = 12
LETTERBOX_PAD_BOTTOM = 12
LETTERBOX_COLOR: Tuple[int, int, int] = (114, 114, 114)

DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 4
DEFAULT_SEED = 42


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy RNGs inside each DataLoader worker."""
    try:
        import torch

        worker_seed = torch.initial_seed() % (2**32)
    except ImportError:
        worker_seed = DEFAULT_SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def letterbox_image(
    image: np.ndarray,
    content_width: int = TARGET_WIDTH,
    content_height: int = TARGET_HEIGHT,
    pad_top: int = LETTERBOX_PAD_TOP,
    pad_bottom: int = LETTERBOX_PAD_BOTTOM,
    color: Tuple[int, int, int] = LETTERBOX_COLOR,
) -> np.ndarray:
    """Resize image to ``(content_width, content_height)`` and pad top/bottom.

    Default produces a ``(384, 640, 3)`` image with 12 px borders above and
    below the ``(360, 640, 3)`` frame.
    """
    if image.shape[1] != content_width or image.shape[0] != content_height:
        resized = cv2.resize(image, (content_width, content_height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image
    return cv2.copyMakeBorder(
        resized,
        top=pad_top,
        bottom=pad_bottom,
        left=0,
        right=0,
        borderType=cv2.BORDER_CONSTANT,
        value=color,
    )


def preprocess_val_image(
    bgr_image: np.ndarray,
    content_width: int = TARGET_WIDTH,
    content_height: int = TARGET_HEIGHT,
    pad_top: int = LETTERBOX_PAD_TOP,
    pad_bottom: int = LETTERBOX_PAD_BOTTOM,
    color: Tuple[int, int, int] = LETTERBOX_COLOR,
) -> np.ndarray:
    """Validation/inference preprocessing shared by BDD100K and demoDataset.

    Converts BGR -> RGB, resizes to ``640x360``, letterboxes to ``640x384``
    (12 px top and bottom), and returns contiguous CHW ``uint8`` ``(3, 384, 640)``.
    """
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    padded = letterbox_image(
        rgb,
        content_width=content_width,
        content_height=content_height,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        color=color,
    )
    return np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.uint8)


def aug_config_from_hyp(hyp: Optional[Mapping[str, Any]]) -> AugmentationConfig:
    """Build an :class:`AugmentationConfig` from a TwinLiteNet+ hyperparameter dict.

    Accepts both YOLOv5-style keys (``hsv_h``, ``hsv_s``, ``hsv_v``, ``fliplr``)
    and ``AugmentationConfig`` field names (``h_gain``, ``s_gain``, ``v_gain``,
    ``hflip_prob``). Missing keys fall back to :class:`AugmentationConfig` defaults.
    """
    if not hyp:
        return AugmentationConfig()

    def _pick(keys: Tuple[str, ...], default: Any) -> Any:
        for key in keys:
            if key in hyp and hyp[key] is not None:
                return hyp[key]
        return default

    defaults = AugmentationConfig()
    return AugmentationConfig(
        affine_prob=float(_pick(("affine_prob",), defaults.affine_prob)),
        degrees=float(_pick(("degrees",), defaults.degrees)),
        translate=float(_pick(("translate",), defaults.translate)),
        scale=float(_pick(("scale",), defaults.scale)),
        shear=float(_pick(("shear",), defaults.shear)),
        hflip_prob=float(_pick(("hflip_prob", "fliplr"), defaults.hflip_prob)),
        crop_prob=float(_pick(("crop_prob",), defaults.crop_prob)),
        crop_min_ratio=float(_pick(("crop_min_ratio",), defaults.crop_min_ratio)),
        hsv_prob=float(_pick(("hsv_prob",), defaults.hsv_prob)),
        h_gain=float(_pick(("h_gain", "hsv_h"), defaults.h_gain)),
        s_gain=float(_pick(("s_gain", "hsv_s"), defaults.s_gain)),
        v_gain=float(_pick(("v_gain", "hsv_v"), defaults.v_gain)),
        blur_prob=float(_pick(("blur_prob",), defaults.blur_prob)),
        blur_kernel_choices=tuple(_pick(("blur_kernel_choices",), defaults.blur_kernel_choices)),
    )


def _normalize_task(task: Optional[str]) -> Optional[str]:
    if task is None:
        return None
    upper = task.upper()
    if upper in ("MULTI", "BOTH", "ALL"):
        return None
    if upper in ("DA", "LL"):
        return upper
    raise ValueError(f"Invalid task {task!r}; expected None/'multi', 'DA', or 'LL'.")


class TwinLiteNetPlusDataset:
    """BDD100K dataset for TwinLiteNet+ (640x384 letterboxed input, 640x360 targets)."""

    def __init__(
        self,
        split: str = "train",
        root: Optional[Union[str, Path]] = None,
        layout: str = "twinlitenet_plus",
        task: Optional[str] = None,
        hyp: Optional[Mapping[str, Any]] = None,
        augment: Optional[bool] = None,
        seed: Optional[int] = None,
        target_width: int = TARGET_WIDTH,
        target_height: int = TARGET_HEIGHT,
        pad_top: int = LETTERBOX_PAD_TOP,
        pad_bottom: int = LETTERBOX_PAD_BOTTOM,
    ) -> None:
        self.split = split
        self.layout = layout
        self.task = _normalize_task(task)
        self.target_width = target_width
        self.target_height = target_height
        self.pad_top = pad_top
        self.pad_bottom = pad_bottom

        # Never augment validation regardless of caller defaults.
        self.augment = (split == "train") if augment is None else (bool(augment) and split == "train")
        self.hyp: Dict[str, Any] = dict(hyp) if hyp is not None else {}
        self.aug_config = aug_config_from_hyp(self.hyp)
        self._rng = np.random.default_rng(seed) if seed is not None else None

        require_da = self.task in (None, "DA")
        require_ll = self.task in (None, "LL")
        self.samples: List[BDDSample] = index_bdd100k_split(
            split=split,
            root=root,
            layout=layout,
            require_drivable=require_da,
            require_lane=require_ll,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, np.ndarray, Any]:
        sample = self.samples[idx]

        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {sample.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.target_width or rgb.shape[0] != self.target_height:
            rgb = cv2.resize(rgb, (self.target_width, self.target_height), interpolation=cv2.INTER_LINEAR)

        masks: List[np.ndarray] = []
        if self.task in (None, "DA"):
            masks.append(read_mask(sample.drivable_mask_path))
        if self.task in (None, "LL"):
            masks.append(read_mask(sample.lane_mask_path))

        if self.augment:
            rng = self._rng if self._rng is not None else np.random.default_rng()
            rgb, masks = apply_augmentations(
                rgb,
                masks,
                config=self.aug_config,
                rng=rng,
                color_order="RGB",
            )

        padded_rgb = letterbox_image(
            rgb,
            content_width=self.target_width,
            content_height=self.target_height,
            pad_top=self.pad_top,
            pad_bottom=self.pad_bottom,
        )
        image_chw = np.ascontiguousarray(padded_rgb.transpose(2, 0, 1), dtype=np.uint8)

        targets = [
            mask_to_target(m, width=self.target_width, height=self.target_height)
            for m in masks
        ]

        if self.task is None:
            return str(sample.image_path), image_chw, (targets[0], targets[1])
        return str(sample.image_path), image_chw, targets[0]


# Upstream-style aliases.
BDD100KDataset = TwinLiteNetPlusDataset
MyDataset = TwinLiteNetPlusDataset


def build_twinlitenet_plus_dataloaders(
    root: Optional[Union[str, Path]] = None,
    layout: str = "twinlitenet_plus",
    task: Optional[str] = None,
    hyp: Optional[Mapping[str, Any]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool = True,
    seed: int = DEFAULT_SEED,
) -> Tuple[Any, Any]:
    """Create seeded train and validation DataLoaders for TwinLiteNet+.

    Default batch size is 16. Validation never applies augmentation or shuffling.
    """
    import torch
    from torch.utils.data import DataLoader

    train_ds = TwinLiteNetPlusDataset(
        split="train",
        root=root,
        layout=layout,
        task=task,
        hyp=hyp,
        augment=True,
        seed=seed,
    )
    val_ds = TwinLiteNetPlusDataset(
        split="val",
        root=root,
        layout=layout,
        task=task,
        hyp=None,
        augment=False,
    )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
    )
    return train_loader, val_loader
