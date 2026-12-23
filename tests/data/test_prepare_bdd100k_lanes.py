"""Synthetic unit tests for scripts/prepare_bdd100k_lanes.py."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_bdd100k_lanes import (
    convert_split_json,
    convert_split_json_dir,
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


def test_rasterize_v1_frame_lanes_with_lines_and_bezier() -> None:
    frame = {
        "name": "v1_sample",
        "frames": [
            {
                "timestamp": 10000,
                "objects": [
                    {
                        "category": "lane/single white",
                        "poly2d": [[10, 50, "L"], [90, 50, "L"]],
                    },
                    {
                        "category": "lane/road curb",
                        "poly2d": [
                            [10, 20, "C"],
                            [30, 5, "C"],
                            [70, 5, "C"],
                            [90, 20, "L"],
                        ],
                    },
                    {
                        "category": "area/drivable",
                        "poly2d": [[0, 60, "L"], [99, 60, "L"]],
                    },
                ],
            }
        ],
    }

    mask = rasterize_frame_lanes(frame, width=100, height=80, thickness=4)
    assert mask.shape == (80, 100)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[50, 50] == 255  # straight line midpoint
    assert mask[9, 50] == 255  # Bezier midpoint at t=0.5 is y=8.75 -> row 9
    assert mask[60, 50] == 0  # area/drivable must be ignored


def test_convert_split_json_dir_writes_pngs(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels_json" / "val"
    labels_dir.mkdir(parents=True)
    (labels_dir / "x.json").write_text(
        json.dumps(
            {
                "name": "x",
                "frames": [
                    {
                        "objects": [
                            {
                                "category": "lane/double yellow",
                                "poly2d": [[5, 10, "L"], [45, 10, "L"]],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (labels_dir / "y.json").write_text(
        json.dumps({"name": "y", "frames": [{"objects": []}]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "lane_line_annotations" / "val"
    written, with_lanes = convert_split_json_dir(labels_dir, out_dir, width=64, height=36, thickness=3)

    assert written == 2
    assert with_lanes == 1
    mask_x = cv2.imread(str(out_dir / "x.png"), cv2.IMREAD_GRAYSCALE)
    mask_y = cv2.imread(str(out_dir / "y.png"), cv2.IMREAD_GRAYSCALE)
    assert mask_x is not None and mask_x.shape == (36, 64) and mask_x.any()
    assert mask_y is not None and mask_y.shape == (36, 64) and not mask_y.any()
