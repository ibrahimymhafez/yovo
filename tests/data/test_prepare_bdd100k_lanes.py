"""Synthetic unit tests for scripts/prepare_bdd100k_lanes.py."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_bdd100k_lanes import (
    convert_split,
    convert_split_dir,
    convert_split_json,
    rasterize_frame_lanes,
)


def test_rasterize_frame_lanes_draws_only_lane_category() -> None:
    frame = {
        "name": "img_001.jpg",
        "labels": [
            {
                "category": "lane",
                "poly2d": [
                    {
                        "vertices": [[10, 50], [90, 50]],
                        "types": "LL",
                        "closed": False,
                    }
                ],
            },
            {
                "category": "car",
                "poly2d": [
                    {
                        "vertices": [[10, 10], [30, 10], [30, 30], [10, 30]],
                        "closed": True,
                    }
                ],
            },
        ],
    }

    mask = rasterize_frame_lanes(frame, width=100, height=80, thickness=4)
    assert mask.shape == (80, 100)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[50, 50] == 255
    assert mask[20, 20] == 0  # car polygon must be ignored


def test_convert_split_json_writes_pngs(tmp_path: Path) -> None:
    labels = [
        {
            "name": "a.jpg",
            "labels": [
                {
                    "category": "lane",
                    "poly2d": [{"vertices": [[5, 10], [45, 10]], "closed": False}],
                }
            ],
        },
        {"name": "b.jpg", "labels": []},
    ]
    json_path = tmp_path / "bdd100k_labels_images_val.json"
    json_path.write_text(json.dumps(labels), encoding="utf-8")

    out_dir = tmp_path / "lane_line_annotations" / "val"
    written, with_lanes = convert_split_json(json_path, out_dir, width=64, height=36, thickness=3)

    assert written == 2
    assert with_lanes == 1
    mask_a = cv2.imread(str(out_dir / "a.png"), cv2.IMREAD_GRAYSCALE)
    mask_b = cv2.imread(str(out_dir / "b.png"), cv2.IMREAD_GRAYSCALE)
    assert mask_a is not None and mask_a.shape == (36, 64) and mask_a.any()
    assert mask_b is not None and mask_b.shape == (36, 64) and not mask_b.any()


def test_convert_split_dir_per_image_100k_schema(tmp_path: Path) -> None:
    split_dir = tmp_path / "labels" / "val"
    split_dir.mkdir(parents=True)
    frame_a = {
        "name": "sample_a",
        "frames": [
            {
                "timestamp": 10000,
                "objects": [
                    {
                        "category": "lane/single white",
                        "poly2d": [[5.0, 18.0, "L"], [55.0, 18.0, "L"]],
                    },
                    {
                        "category": "car",
                        "box2d": {"x1": 1, "y1": 1, "x2": 10, "y2": 10},
                    },
                ],
            }
        ],
    }
    frame_b = {"name": "sample_b", "frames": [{"timestamp": 10000, "objects": []}]}
    (split_dir / "sample_a.json").write_text(json.dumps(frame_a), encoding="utf-8")
    (split_dir / "sample_b.json").write_text(json.dumps(frame_b), encoding="utf-8")

    out_dir = tmp_path / "lane_line_annotations" / "val"
    written, with_lanes = convert_split(
        tmp_path / "labels", "val", out_dir, width=64, height=36, thickness=3
    )

    assert written == 2
    assert with_lanes == 1
    mask_a = cv2.imread(str(out_dir / "sample_a.png"), cv2.IMREAD_GRAYSCALE)
    mask_b = cv2.imread(str(out_dir / "sample_b.png"), cv2.IMREAD_GRAYSCALE)
    assert mask_a is not None and mask_a[18, 30] == 255
    assert mask_b is not None and not mask_b.any()
