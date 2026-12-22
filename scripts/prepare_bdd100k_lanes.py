"""Rasterize BDD100K lane line JSON annotations into binary PNG masks.

Reads ``bdd100k_labels_images_train.json`` and ``bdd100k_labels_images_val.json``
(from ``bdd100k_labels.zip``) and writes single-channel ``uint8`` PNG masks
with ``0`` = background and ``255`` = lane line foreground, matching
``models/bdd_common.py::mask_to_target`` (foreground threshold ``value > 1``).

Example:
    python scripts/prepare_bdd100k_lanes.py \\
        --labels-dir data/bdd100k/labels \\
        --out-dir data/bdd100k/lane_line_annotations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import cv2
import numpy as np

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_LINE_THICKNESS = 8
LANE_CATEGORY = "lane"


def rasterize_frame_lanes(
    frame: Dict[str, Any],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> np.ndarray:
    """Draw all ``lane`` polylines in a single BDD100K frame onto a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    labels = frame.get("labels") or []
    for label in labels:
        if label.get("category") != LANE_CATEGORY:
            continue
        for poly in label.get("poly2d") or []:
            vertices = poly.get("vertices")
            if not vertices or len(vertices) < 2:
                continue
            pts = np.round(np.asarray(vertices, dtype=np.float32)).astype(np.int32)
            pts = pts.reshape((-1, 1, 2))
            is_closed = bool(poly.get("closed", False))
            cv2.polylines(
                mask,
                [pts],
                isClosed=is_closed,
                color=255,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def convert_split_json(
    json_path: Path,
    out_split_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> Tuple[int, int]:
    """Convert one BDD100K split JSON file into per-image PNG masks.

    Returns:
        Tuple ``(num_frames_written, num_frames_with_lanes)``.
    """
    if not json_path.is_file():
        raise FileNotFoundError(f"BDD100K labels JSON not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        frames = json.load(f)

    out_split_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with_lanes = 0

    for frame in frames:
        name = frame.get("name")
        if not name:
            continue
        stem = Path(name).stem
        mask = rasterize_frame_lanes(frame, width=width, height=height, thickness=thickness)
        if mask.any():
            with_lanes += 1
        cv2.imwrite(str(out_split_dir / f"{stem}.png"), mask)
        written += 1

    return written, with_lanes


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rasterize BDD100K lane JSON labels to PNG masks.")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Directory containing bdd100k_labels_images_train.json and _val.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory where train/ and val/ PNG mask folders will be created",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val"),
        choices=("train", "val"),
        help="Dataset splits to convert (default: train val)",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--thickness", type=int, default=DEFAULT_LINE_THICKNESS)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    for split in args.splits:
        json_path = args.labels_dir / f"bdd100k_labels_images_{split}.json"
        out_split_dir = args.out_dir / split
        written, with_lanes = convert_split_json(
            json_path=json_path,
            out_split_dir=out_split_dir,
            width=args.width,
            height=args.height,
            thickness=args.thickness,
        )
        print(
            f"[{split}] wrote {written} masks to {out_split_dir} "
            f"({with_lanes} contain lane pixels)"
        )


if __name__ == "__main__":
    main()
