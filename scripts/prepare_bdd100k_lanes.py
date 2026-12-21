"""Rasterize BDD100K lane line JSON annotations into binary PNG masks.

Supports both BDD100K label formats from ``bdd100k_labels.zip``:
  1. Legacy merged split JSON: ``<labels_dir>/bdd100k_labels_images_<split>.json``
     (list of frames with ``labels`` and ``category == "lane"``).
  2. Per-image JSON directory: ``<labels_dir>/<split>/*.json`` or
     ``<labels_dir>/100k/<split>/*.json`` (each file has ``frames[0]["objects"]``
     with ``category`` like ``"lane/single white"`` and ``poly2d`` as
     ``[[x, y, type], ...]``).

Writes single-channel ``uint8`` PNG masks with ``0`` = background and ``255`` =
lane line foreground, matching ``models/bdd_common.py::mask_to_target``.

Example:
    python scripts/prepare_bdd100k_lanes.py \\
        --labels-dir data/bdd100k/labels \\
        --out-dir data/bdd100k/lane_line_annotations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_LINE_THICKNESS = 8
LANE_CATEGORY = "lane"


def _is_lane_category(category: Any) -> bool:
    if not isinstance(category, str):
        return False
    return category == LANE_CATEGORY or category.startswith(f"{LANE_CATEGORY}/")


def _extract_frame_labels(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return annotation objects from either merged or per-image BDD100K JSON."""
    if "labels" in frame and frame["labels"]:
        return frame["labels"]
    frames = frame.get("frames") or []
    if frames and isinstance(frames, list) and isinstance(frames[0], dict):
        return frames[0].get("objects") or []
    return []


def _extract_polylines(poly2d: Any) -> List[Tuple[List[List[float]], bool]]:
    """Normalize ``poly2d`` into ``(vertices_xy, is_closed)`` pairs."""
    if not poly2d or not isinstance(poly2d, list):
        return []

    first = poly2d[0]
    # Legacy format: list of {"vertices": [[x, y], ...], "closed": bool}
    if isinstance(first, dict):
        out: List[Tuple[List[List[float]], bool]] = []
        for poly in poly2d:
            vertices = poly.get("vertices")
            if vertices and len(vertices) >= 2:
                out.append((vertices, bool(poly.get("closed", False))))
        return out

    # Per-image 100k format: poly2d is directly [[x, y, "L"|"C"], ...]
    if isinstance(first, (list, tuple)) and len(poly2d) >= 2:
        vertices = [[float(pt[0]), float(pt[1])] for pt in poly2d if len(pt) >= 2]
        if len(vertices) >= 2:
            return [(vertices, False)]
    return []


def rasterize_frame_lanes(
    frame: Dict[str, Any],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> np.ndarray:
    """Draw all lane polylines in a single BDD100K frame onto a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for label in _extract_frame_labels(frame):
        if not _is_lane_category(label.get("category")):
            continue
        for vertices, is_closed in _extract_polylines(label.get("poly2d")):
            pts = np.round(np.asarray(vertices, dtype=np.float32)).astype(np.int32)
            pts = pts.reshape((-1, 1, 2))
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
    """Convert one merged BDD100K split JSON file into per-image PNG masks."""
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


def convert_split_dir(
    json_dir: Path,
    out_split_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> Tuple[int, int]:
    """Convert a directory of per-image BDD100K JSON files into PNG masks."""
    if not json_dir.is_dir():
        raise FileNotFoundError(f"BDD100K labels directory not found: {json_dir}")

    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON label files found in: {json_dir}")

    out_split_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with_lanes = 0

    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as f:
            frame = json.load(f)
        stem = Path(frame.get("name") or json_path.stem).stem
        mask = rasterize_frame_lanes(frame, width=width, height=height, thickness=thickness)
        if mask.any():
            with_lanes += 1
        cv2.imwrite(str(out_split_dir / f"{stem}.png"), mask)
        written += 1

    return written, with_lanes


def convert_split(
    labels_dir: Path,
    split: str,
    out_split_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> Tuple[int, int]:
    """Auto-detect merged split JSON vs per-image JSON directory and convert."""
    merged_json = labels_dir / f"bdd100k_labels_images_{split}.json"
    if merged_json.is_file():
        return convert_split_json(
            merged_json, out_split_dir, width=width, height=height, thickness=thickness
        )

    for candidate in (labels_dir / split, labels_dir / "100k" / split):
        if candidate.is_dir():
            return convert_split_dir(
                candidate, out_split_dir, width=width, height=height, thickness=thickness
            )

    raise FileNotFoundError(
        f"Could not find BDD100K labels for split={split!r} under {labels_dir} "
        f"(checked {merged_json.name}, {split}/, and 100k/{split}/)."
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rasterize BDD100K lane JSON labels to PNG masks.")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        required=True,
        help="Directory containing merged split JSONs or per-image <split>/ JSON folders",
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
        out_split_dir = args.out_dir / split
        written, with_lanes = convert_split(
            labels_dir=args.labels_dir,
            split=split,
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
