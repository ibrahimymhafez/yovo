import numpy as np
import pytest
import torch

from evaluation.benchmark import build_model
from evaluation.metrics import ConfusionMatrix
from inference.visualize import (DRIVABLE_PALETTE, ERROR_COLORS, colorize,
                                 denormalize_image, error_map, hstack_images,
                                 load_checkpoint_into, load_image, make_panel,
                                 overlay, predict, preprocess, save_image,
                                 to_label_map)


def test_to_label_map_argmax_and_rejections():
    scores = np.array([[[0.1, 0.9]], [[0.9, 0.1]]], dtype=np.float32)   # (2,1,2)
    assert to_label_map(scores).tolist() == [[1, 0]]
    assert to_label_map(torch.tensor(scores)[None]).tolist() == [[1, 0]]  # batch of 1
    with pytest.raises(ValueError):
        to_label_map(np.zeros((2, 2, 4, 4), dtype=np.float32))          # batch of 2
    with pytest.raises(ValueError):
        to_label_map(np.zeros((2, 4, 4), dtype=np.int64))               # ambiguous
    with pytest.raises(ValueError):
        to_label_map(np.zeros((4, 4), dtype=np.float32))                # float 2-D


def test_colorize_with_ignored_pixels():
    out = colorize([[0, 1], [1, 255]], DRIVABLE_PALETTE)
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[0, 1].tolist() == [30, 144, 255]
    assert out[1, 1].tolist() == list(ERROR_COLORS["ignored"])


def test_overlay_blend_values():
    img = np.full((2, 2, 3), 100, dtype=np.uint8)
    pal = np.array([[0, 0, 0], [200, 100, 0]], dtype=np.uint8)
    out = overlay(img, [[0, 1], [0, 255]], pal, alpha=0.5)
    assert out[0, 1].tolist() == [150, 100, 50]
    for rc in [(0, 0), (1, 0), (1, 1)]:                  # background + ignored untouched
        assert out[rc].tolist() == [100, 100, 100]
    with pytest.raises(ValueError):
        overlay(img, [[0, 1]], pal)                        # shape mismatch
    with pytest.raises(ValueError):
        overlay(img, [[0, 1], [0, 1]], pal, alpha=1.5)


def test_error_map_colors_and_counts():
    pred, tgt = [[1, 1, 0, 0]], [[1, 0, 1, 0]]
    rgb, c = error_map(pred, tgt)
    assert c == {"tp": 1, "fp": 1, "fn": 1}
    assert rgb[0, 0].tolist() == list(ERROR_COLORS["tp"])
    assert rgb[0, 1].tolist() == list(ERROR_COLORS["fp"])
    assert rgb[0, 2].tolist() == list(ERROR_COLORS["fn"])
    assert rgb[0, 3].tolist() == [0, 0, 0]


def test_error_map_ignore_index():
    rgb, c = error_map([[1, 1, 0, 0]], [[1, 255, 1, 0]], ignore_index=255)
    assert c == {"tp": 1, "fp": 0, "fn": 1}              # ignored pixel is not an FP
    assert rgb[0, 1].tolist() == list(ERROR_COLORS["ignored"])
    assert c["tp"] / (c["tp"] + c["fp"] + c["fn"]) == pytest.approx(0.5)


def test_error_map_counts_agree_with_confusion_matrix_iou():
    torch.manual_seed(0)
    p, t = torch.randint(0, 2, (1, 8, 8)), torch.randint(0, 2, (1, 8, 8))
    _, c = error_map(p, t)
    cm = ConfusionMatrix(2)
    cm.update(p, t)
    assert cm.compute()["iou"][1] == pytest.approx(c["tp"] / (c["tp"] + c["fp"] + c["fn"]))


def test_denormalize_roundtrip_and_bgr():
    x = torch.tensor([[[-1.0, 1.0]]] * 3)                 # (3,1,2) normalized
    out = denormalize_image(x, mean=(0.5,) * 3, std=(0.5,) * 3)
    assert out.shape == (1, 2, 3) and out[0].tolist() == [[0, 0, 0], [255, 255, 255]]
    bgr = torch.zeros(3, 1, 2)
    bgr[0] = 1.0                                          # channel 0 = B
    rgb = denormalize_image(bgr, bgr=True)
    assert rgb[0, 0].tolist() == [0, 0, 255]
    assert denormalize_image(torch.full((3, 1, 1), 0.2))[0, 0, 0] == 51


def test_preprocess_resize_and_normalize():
    img = np.full((4, 4, 3), 255, dtype=np.uint8)
    x = preprocess(img, size_hw=(8, 8), mean=(0.5,) * 3, std=(0.5,) * 3)
    assert tuple(x.shape) == (1, 3, 8, 8)
    assert torch.allclose(x, torch.ones_like(x))          # (1-.5)/.5
    with pytest.raises(ValueError):
        preprocess(np.zeros((4, 4, 3), dtype=np.float32))


def test_hstack_width_and_validation():
    a, b = np.zeros((4, 5, 3), np.uint8), np.full((4, 5, 3), 9, np.uint8)
    out = hstack_images([a, b], gap=2, gap_color=(7, 7, 7))
    assert out.shape == (4, 12, 3) and out[0, 5].tolist() == [7, 7, 7]
    with pytest.raises(ValueError):
        hstack_images([a, np.zeros((3, 5, 3), np.uint8)])


def test_make_panel_widths():
    img = np.zeros((6, 8, 3), np.uint8)
    z = np.zeros((6, 8), np.int64)
    assert make_panel(img, z, z).shape == (6, 8 * 2 + 4, 3)
    assert make_panel(img, z, z, z, z).shape == (6, 8 * 5 + 4 * 4, 3)
    with pytest.raises(ValueError):
        make_panel(img, z, z, gt_da=z)


@pytest.mark.parametrize("name", ["twinlitenet", "twinlitenet_plus_nano"])
def test_predict_real_models(name):
    model = build_model(name)
    da, ll = predict(model, torch.randn(1, 3, 64, 96))
    assert da.shape == ll.shape == (64, 96)
    assert set(np.unique(da)) <= {0, 1} and set(np.unique(ll)) <= {0, 1}
    with pytest.raises(ValueError):
        predict(model, torch.randn(1, 3, 63, 96))


def test_checkpoint_loading_member2_format_and_module_prefix(tmp_path):
    torch.manual_seed(1)
    src = build_model("twinlitenet_plus_nano")
    ckpt = {"epoch": 3, "best_score": 0.5, "model_state_dict": src.state_dict(),
            "optimizer_state_dict": None, "config": {"betas": (0.9, 0.999)}}
    p = tmp_path / "best.pth"
    torch.save(ckpt, p)
    torch.manual_seed(2)
    dst = load_checkpoint_into(build_model("twinlitenet_plus_nano"), p)
    for (k, a), (_, b) in zip(src.state_dict().items(), dst.state_dict().items()):
        assert torch.equal(a, b), k

    p2 = tmp_path / "raw.pth"
    torch.save({"module." + k: v for k, v in src.state_dict().items()}, p2)
    dst2 = load_checkpoint_into(build_model("twinlitenet_plus_nano"), p2)
    assert torch.equal(next(iter(src.state_dict().values())), next(iter(dst2.state_dict().values())))


def test_save_and_load_image_roundtrip(tmp_path):
    pytest.importorskip("matplotlib")
    img = (np.arange(4 * 5 * 3).reshape(4, 5, 3) * 3 % 256).astype(np.uint8)
    p = tmp_path / "sub" / "x.png"
    save_image(img, p)
    assert np.array_equal(load_image(p), img)