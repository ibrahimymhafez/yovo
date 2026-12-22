"""BDD100K dataset and DataLoader builders for TwinLiteNet.

Reference: https://github.com/chequanghuy/TwinLiteNet (DataSet.py)

Returns ``(path, image, (drivable, lane))`` where:
    - ``path`` is the string path to the source image
    - ``image`` is a ``uint8`` RGB array of shape ``(3, 360, 640)`` (CHW)
    - ``drivable`` and ``lane`` are ``float32`` arrays of shape ``(2, 360, 640)``
      with channel 0 = background and channel 1 = foreground.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import cv2
import numpy as np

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

DEFAULT_BATCH_SIZE = 32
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


class TwinLiteNetDataset:
    """BDD100K multi-task dataset for TwinLiteNet (640x360 RGB uint8)."""

    def __init__(
        self,
        split: str = "train",
        root: Optional[Union[str, Path]] = None,
        layout: str = "twinlitenet",
        width: int = TARGET_WIDTH,
        height: int = TARGET_HEIGHT,
        augment: Optional[bool] = None,
        aug_config: Optional[AugmentationConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.split = split
        self.width = width
        self.height = height
        self.layout = layout
        # Never augment validation regardless of caller defaults.
        self.augment = (split == "train") if augment is None else (bool(augment) and split == "train")
        self.aug_config = aug_config if aug_config is not None else AugmentationConfig()
        self._rng = np.random.default_rng(seed) if seed is not None else None

        self.samples: List[BDDSample] = index_bdd100k_split(
            split=split,
            root=root,
            layout=layout,
            require_drivable=True,
            require_lane=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[str, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        sample = self.samples[idx]

        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {sample.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        da_mask = read_mask(sample.drivable_mask_path)
        ll_mask = read_mask(sample.lane_mask_path)

        if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
            rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            rng = self._rng if self._rng is not None else np.random.default_rng()
            rgb, (da_mask, ll_mask) = apply_augmentations(
                rgb,
                [da_mask, ll_mask],
                config=self.aug_config,
                rng=rng,
                color_order="RGB",
            )

        drivable = mask_to_target(da_mask, width=self.width, height=self.height)
        lane = mask_to_target(ll_mask, width=self.width, height=self.height)

        # Return CHW uint8 RGB image (3, H, W).
        image_chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.uint8)
        return str(sample.image_path), image_chw, (drivable, lane)


# Alias matching the upstream TwinLiteNet class name.
MyDataset = TwinLiteNetDataset


def build_twinlitenet_dataloaders(
    root: Optional[Union[str, Path]] = None,
    layout: str = "twinlitenet",
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool = True,
    seed: int = DEFAULT_SEED,
    aug_config: Optional[AugmentationConfig] = None,
) -> Tuple[Any, Any]:
    """Create seeded train and validation DataLoaders for TwinLiteNet.

    Default batch size is 32. Validation never applies augmentation or shuffling.
    """
    import torch
    from torch.utils.data import DataLoader

    train_ds = TwinLiteNetDataset(
        split="train",
        root=root,
        layout=layout,
        augment=True,
        aug_config=aug_config,
        seed=seed,
    )
    val_ds = TwinLiteNetDataset(
        split="val",
        root=root,
        layout=layout,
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
