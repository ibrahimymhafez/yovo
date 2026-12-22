"""Inference/demo loader for TwinLiteNet+ (images, folders, and videos).

Reference: https://github.com/chequanghuy/TwinLiteNetPlus (demoDataset.py)

Applies the exact same validation preprocessing defined in
``models/twinlitenet_plus/BDD100K.py`` (``preprocess_val_image``):
    BGR -> RGB -> resize 640x360 -> letterbox 12 px top/bottom -> (3, 384, 640) uint8.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np

from models.bdd_common import IMAGE_EXTENSIONS, TARGET_HEIGHT, TARGET_WIDTH
from models.twinlitenet_plus.BDD100K import (
    LETTERBOX_COLOR,
    LETTERBOX_PAD_BOTTOM,
    LETTERBOX_PAD_TOP,
    preprocess_val_image,
)

VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")


class DemoDataset:
    """Iterate over a single image, folder of images/videos, or a video file.

    Each iteration yields ``(path, preprocessed_image, original_bgr)`` where:
        - ``path`` is the file path (with ``#frame_NNNNNN`` suffix for video frames)
        - ``preprocessed_image`` is ``uint8`` RGB CHW ``(3, 384, 640)`` matching
          validation preprocessing in :func:`preprocess_val_image`
        - ``original_bgr`` is the unpadded source frame (BGR ``uint8`` HWC)
    """

    def __init__(
        self,
        source: Union[str, Path],
        content_width: int = TARGET_WIDTH,
        content_height: int = TARGET_HEIGHT,
        pad_top: int = LETTERBOX_PAD_TOP,
        pad_bottom: int = LETTERBOX_PAD_BOTTOM,
        pad_color: Tuple[int, int, int] = LETTERBOX_COLOR,
    ) -> None:
        self.source = Path(source)
        self.content_width = content_width
        self.content_height = content_height
        self.pad_top = pad_top
        self.pad_bottom = pad_bottom
        self.pad_color = pad_color

        if not self.source.exists():
            raise FileNotFoundError(f"Demo source path not found: {self.source}")

        self.images: List[Path] = []
        self.videos: List[Path] = []

        if self.source.is_dir():
            entries = sorted(p for p in self.source.iterdir() if p.is_file())
            self.images = [p for p in entries if p.suffix.lower() in IMAGE_EXTENSIONS]
            self.videos = [p for p in entries if p.suffix.lower() in VIDEO_EXTENSIONS]
        elif self.source.is_file():
            suffix = self.source.suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                self.images = [self.source]
            elif suffix in VIDEO_EXTENSIONS:
                self.videos = [self.source]
            else:
                supported = ", ".join(IMAGE_EXTENSIONS + VIDEO_EXTENSIONS)
                raise ValueError(
                    f"Unsupported file extension {suffix!r} for {self.source}; "
                    f"supported: {supported}"
                )

        if not self.images and not self.videos:
            raise FileNotFoundError(f"No supported image or video files found in: {self.source}")

        self._cap: Optional[cv2.VideoCapture] = None

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        return preprocess_val_image(
            bgr,
            content_width=self.content_width,
            content_height=self.content_height,
            pad_top=self.pad_top,
            pad_bottom=self.pad_bottom,
            color=self.pad_color,
        )

    def __iter__(self) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
        for img_path in self.images:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Failed to decode image: {img_path}")
            yield str(img_path), self._preprocess(bgr), bgr

        for vid_path in self.videos:
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise ValueError(f"Failed to open video file: {vid_path}")
            self._cap = cap
            frame_idx = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield f"{vid_path}#frame_{frame_idx:06d}", self._preprocess(frame), frame
                    frame_idx += 1
            finally:
                cap.release()
                self._cap = None

    def __len__(self) -> int:
        total = len(self.images)
        for vid_path in self.videos:
            cap = cv2.VideoCapture(str(vid_path))
            if cap.isOpened():
                try:
                    total += int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                finally:
                    cap.release()
        return total

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# Upstream-style aliases.
LoadImages = DemoDataset
LoadStreams = DemoDataset
