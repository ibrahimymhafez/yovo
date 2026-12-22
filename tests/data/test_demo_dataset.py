"""Synthetic unit tests for models/twinlitenet_plus/demoDataset.py."""

import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest


def _load_modules():
    """Load BDD100K.py and demoDataset.py even when torch is not installed."""
    try:
        import models.twinlitenet_plus.BDD100K as bdd_mod
        import models.twinlitenet_plus.demoDataset as demo_mod

        return bdd_mod, demo_mod
    except ModuleNotFoundError:
        repo_root = Path(__file__).resolve().parents[2]
        pkg_dir = repo_root / "models" / "twinlitenet_plus"

        # Register a lightweight package stub so relative/absolute submodule imports avoid __init__.py.
        pkg_stub = types.ModuleType("models.twinlitenet_plus")
        pkg_stub.__path__ = [str(pkg_dir)]
        sys.modules.setdefault("models.twinlitenet_plus", pkg_stub)

        bdd_spec = importlib.util.spec_from_file_location(
            "models.twinlitenet_plus.BDD100K", pkg_dir / "BDD100K.py"
        )
        assert bdd_spec is not None and bdd_spec.loader is not None
        bdd_mod = importlib.util.module_from_spec(bdd_spec)
        sys.modules["models.twinlitenet_plus.BDD100K"] = bdd_mod
        bdd_spec.loader.exec_module(bdd_mod)

        demo_spec = importlib.util.spec_from_file_location(
            "models.twinlitenet_plus.demoDataset", pkg_dir / "demoDataset.py"
        )
        assert demo_spec is not None and demo_spec.loader is not None
        demo_mod = importlib.util.module_from_spec(demo_spec)
        sys.modules["models.twinlitenet_plus.demoDataset"] = demo_mod
        demo_spec.loader.exec_module(demo_mod)
        return bdd_mod, demo_mod


_BDD, _DEMO = _load_modules()
DemoDataset = _DEMO.DemoDataset
preprocess_val_image = _BDD.preprocess_val_image


def _make_bgr(color: tuple[int, int, int]) -> np.ndarray:
    img = np.zeros((72, 128, 3), dtype=np.uint8)
    img[:, :] = color
    return img


def test_single_image_matches_val_preprocessing(tmp_path: Path) -> None:
    img_path = tmp_path / "single.jpg"
    bgr = _make_bgr((30, 120, 220))
    cv2.imwrite(str(img_path), bgr)
    disk_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)

    items = list(DemoDataset(img_path))
    assert len(items) == 1
    path, prep, orig = items[0]

    assert path == str(img_path)
    assert prep.shape == (3, 384, 640)
    assert prep.dtype == np.uint8
    assert np.array_equal(prep, preprocess_val_image(disk_bgr))
    assert np.array_equal(orig, disk_bgr)


def test_folder_loading_sorted(tmp_path: Path) -> None:
    for name in ("b.png", "a.jpg"):
        cv2.imwrite(str(tmp_path / name), _make_bgr((50, 100, 150)))
    (tmp_path / "ignore.txt").write_text("not an image")

    ds = DemoDataset(tmp_path)
    items = list(ds)
    assert len(ds) == 2
    assert [Path(p).name for p, _, _ in items] == ["a.jpg", "b.png"]
    assert all(img.shape == (3, 384, 640) for _, img, _ in items)


def test_video_loading_if_codec_available(tmp_path: Path) -> None:
    vid_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (128, 72),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer not available in this environment")
    for i in range(3):
        writer.write(_make_bgr((20 * i, 80, 180)))
    writer.release()

    ds = DemoDataset(vid_path)
    items = list(ds)
    assert len(items) == 3
    assert items[0][0].endswith("#frame_000000")
    assert all(img.shape == (3, 384, 640) and img.dtype == np.uint8 for _, img, _ in items)


def test_missing_or_unsupported_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DemoDataset(tmp_path / "does_not_exist.jpg")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        DemoDataset(bad_file)
