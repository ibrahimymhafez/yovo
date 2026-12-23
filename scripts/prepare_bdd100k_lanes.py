"""Rasterize BDD100K lane line JSON annotations into binary PNG masks.

Supports both:
  1. Consolidated v2 JSON files (``bdd100k_labels_images_train.json`` and
     ``bdd100k_labels_images_val.json`` from ``bdd100k_labels.zip``).
  2. Per-image v1 JSON directories (``<labels_dir>/train/*.json`` and
     ``<labels_dir>/val/*.json`` with ``frames[].objects[]`` and ``lane/*``
     ``poly2d`` annotations including ``L`` lines and ``C`` cubic Bezier curves).

Writes single-channel ``uint8`` PNG masks with ``0`` = background and
``255`` = lane line foreground, matching ``models/bdd_common.py::mask_to_target``
(foreground threshold ``value > 0``).

Example:
    python scripts/prepare_bdd100k_lanes.py \\
        --labels-dir data/bdd100k/labels_json \\
        --out-dir data/bdd100k/lane_line_annotations
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_LINE_THICKNESS = 8
LANE_CATEGORY = "lane"
BEZIER_STEPS = 20
_BEZIER_T = np.linspace(0.0, 1.0, BEZIER_STEPS + 1, dtype=np.float32)[1:]
_BEZIER_OMT = 1.0 - _BEZIER_T
_BEZIER_W0 = (_BEZIER_OMT**3).astype(np.float32)
_BEZIER_W1 = (3.0 * (_BEZIER_OMT**2) * _BEZIER_T).astype(np.float32)
_BEZIER_W2 = (3.0 * _BEZIER_OMT * (_BEZIER_T**2)).astype(np.float32)
_BEZIER_W3 = (_BEZIER_T**3).astype(np.float32)


def _is_lane_category(category: Any) -> bool:
    return isinstance(category, str) and (
        category == LANE_CATEGORY or category.startswith(f"{LANE_CATEGORY}/")
    )


def _sample_v1_poly2d(raw_pts: Sequence[Sequence[Any]]) -> np.ndarray | None:
    """Convert BDD100K v1 ``poly2d`` vertices (``[x, y, 'L'|'C']``) to polyline points."""
    n = len(raw_pts)
    if n < 2:
        return None

    coords: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in raw_pts]
    types: List[str] = [str(p[2]) if len(p) >= 3 else "L" for p in raw_pts]

    chunks: List[np.ndarray] = [np.asarray([coords[0]], dtype=np.float32)]
    i = 0
    while i < n - 1:
        if types[i] == "C" and i + 3 < n:
            p0, p1, p2, p3 = coords[i], coords[i + 1], coords[i + 2], coords[i + 3]
            bx = _BEZIER_W0 * p0[0] + _BEZIER_W1 * p1[0] + _BEZIER_W2 * p2[0] + _BEZIER_W3 * p3[0]
            by = _BEZIER_W0 * p0[1] + _BEZIER_W1 * p1[1] + _BEZIER_W2 * p2[1] + _BEZIER_W3 * p3[1]
            chunks.append(np.stack([bx, by], axis=1))
            i += 3
        else:
            chunks.append(np.asarray([coords[i + 1]], dtype=np.float32))
            i += 1

    pts = np.concatenate(chunks, axis=0)
    return np.round(pts).astype(np.int32).reshape((-1, 1, 2))


def rasterize_frame_lanes(
    frame: Dict[str, Any],
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
) -> np.ndarray:
    """Draw all ``lane`` / ``lane/*`` polylines in a BDD100K v1 or v2 frame onto a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)

    # Consolidated v2 format: frame["labels"][].poly2d = [{"vertices": [...], "closed": bool}]
    labels = frame.get("labels") or []
    for label in labels:
        if not _is_lane_category(label.get("category")):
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

    # Per-image v1 format: data["frames"][].objects[].poly2d = [[x, y, "L"|"C"], ...]
    for sub_frame in frame.get("frames") or []:
        for obj in sub_frame.get("objects") or []:
            if not _is_lane_category(obj.get("category")):
                continue
            raw_pts = obj.get("poly2d")
            if not raw_pts:
                continue
            pts = _sample_v1_poly2d(raw_pts)
            if pts is None:
                continue
            cv2.polylines(
                mask,
                [pts],
                isClosed=False,
                color=255,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

    return np.where(mask > 0, 255, 0).astype(np.uint8)


def _convert_v1_chunk(
    args: Tuple[List[str], str, int, int, int],
) -> Tuple[int, int]:
    """Worker helper to rasterize a chunk of per-image v1 JSON files."""
    json_paths, out_split_dir_str, width, height, thickness = args
    cv2.setNumThreads(0)
    out_split_dir = Path(out_split_dir_str)
    written = 0
    with_lanes = 0

    for jp in json_paths:
        path = Path(jp)
        with path.open("r", encoding="utf-8") as f:
            frame = json.load(f)
        mask = rasterize_frame_lanes(frame, width=width, height=height, thickness=thickness)
        if mask.any():
            with_lanes += 1
        cv2.imwrite(str(out_split_dir / f"{path.stem}.png"), mask)
        written += 1

    return written, with_lanes


def convert_split_json_dir(
    json_dir: Path,
    out_split_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    thickness: int = DEFAULT_LINE_THICKNESS,
    workers: int = 1,
) -> Tuple[int, int]:
    """Convert a directory of per-image BDD100K v1 JSON files into PNG masks."""
    if not json_dir.is_dir():
        raise FileNotFoundError(f"BDD100K per-image labels directory not found: {json_dir}")

    json_paths = sorted(str(p) for p in json_dir.iterdir() if p.is_file() and p.suffix == ".json")
    if not json_paths:
        raise FileNotFoundError(f"No JSON label files found in: {json_dir}")

    out_split_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 1 or len(json_paths) < 500:
        return _convert_v1_chunk((json_paths, str(out_split_dir), width, height, thickness))

    num_chunks = min(workers * 4, len(json_paths))
    chunk_size = (len(json_paths) + num_chunks - 1) // num_chunks
    chunks = [
        (json_paths[i : i + chunk_size], str(out_split_dir), width, height, thickness)
        for i in range(0, len(json_paths), chunk_size)
    ]

    written = 0
    with_lanes = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for w, wl in ex.map(_convert_v1_chunk, chunks):
            written += w
            with_lanes += wl
    return written, with_lanes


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
        help=(
            "Directory containing bdd100k_labels_images_{train,val}.json "
            "or per-image {train,val}/*.json folders"
        ),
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
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for per-image JSON directories (default: 1)",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    for split in args.splits:
        json_path = args.labels_dir / f"bdd100k_labels_images_{split}.json"
        split_dir = args.labels_dir / split
        out_split_dir = args.out_dir / split
        if json_path.is_file():
            written, with_lanes = convert_split_json(
                json_path=json_path,
                out_split_dir=out_split_dir,
                width=args.width,
                height=args.height,
                thickness=args.thickness,
            )
        elif split_dir.is_dir():
            written, with_lanes = convert_split_json_dir(
                json_dir=split_dir,
                out_split_dir=out_split_dir,
                width=args.width,
                height=args.height,
                thickness=args.thickness,
                workers=args.workers,
            )
        else:
            raise FileNotFoundError(
                f"Neither consolidated JSON ({json_path}) nor per-image JSON directory "
                f"({split_dir}) found for split={split!r}."
            )
        print(
            f"[{split}] wrote {written} masks to {out_split_dir} "
            f"({with_lanes} contain lane pixels)",
            flush=True,
        )


if __name__ == "__main__":
    main()
