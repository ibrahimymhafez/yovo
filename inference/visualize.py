"""
Prediction visualization for TwinLiteNet / TwinLiteNet+.

All drawing functions work on ONE sample at a time and take/return NumPy
arrays (images: uint8 HxWx3 RGB). Label maps are integer HxW; float
channel-first score maps (C,H,W) are argmax'ed. Nothing is resized silently.

CLI (prediction panel for one image):
    python -m inference.visualize --model twinlitenet_plus_nano \
        --checkpoint checkpoints/x/best.pth --image street.jpg --output results/pred.png
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

__all__ = [
    "DRIVABLE_PALETTE", "LANE_PALETTE", "DIRECT_ALT_PALETTE", "ERROR_COLORS",
    "to_label_map", "colorize", "overlay", "error_map", "hstack_images",
    "make_panel", "denormalize_image", "preprocess", "predict",
    "load_checkpoint_into", "load_image", "save_image",
]

# RGB palettes, index = class id (class 0 = background).
DRIVABLE_PALETTE = np.array([[0, 0, 0], [30, 144, 255]], dtype=np.uint8)
LANE_PALETTE = np.array([[0, 0, 0], [255, 215, 0]], dtype=np.uint8)
# 3-class drivable head (direct / alternative), as in the TwinLiteNet+ paper.
DIRECT_ALT_PALETTE = np.array([[0, 0, 0], [255, 0, 0], [0, 0, 255]], dtype=np.uint8)
ERROR_COLORS: Dict[str, Tuple[int, int, int]] = {
    "tp": (0, 200, 0), "fp": (255, 0, 0), "fn": (0, 0, 255), "ignored": (128, 128, 128),
}


# ------------------------------------------------------------------- helpers
def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _as_uint8_rgb(image) -> np.ndarray:
    a = _np(image)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(
            f"image must be uint8 HxWx3, got dtype={a.dtype}, shape={a.shape} "
            "(use denormalize_image for model-input tensors)")
    return a


def to_label_map(x) -> np.ndarray:
    """Single-sample prediction/target -> int64 (H, W) label map.

    float (C,H,W) or (1,C,H,W)  -> argmax over channels (scores / one-hot)
    integer (H,W) or (1,H,W)    -> used as-is
    Anything else (batches, integer (C,H,W) with C>1, float 2-D) raises.
    """
    a = _np(x)
    if a.ndim == 4:
        if a.shape[0] != 1:
            raise ValueError(f"expected a single sample, got batch of {a.shape[0]}")
        a = a[0]
    if a.ndim == 3:
        if np.issubdtype(a.dtype, np.floating):
            return a.argmax(axis=0).astype(np.int64)
        if a.shape[0] != 1:
            raise ValueError(
                f"integer 3-D input of shape {a.shape} is ambiguous (batch vs "
                "one-hot); pass one sample as (H,W) or float one-hot (C,H,W)")
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"cannot interpret array of shape {a.shape} as a label map")
    if np.issubdtype(a.dtype, np.floating):
        raise ValueError("2-D label maps must have an integer dtype")
    return a.astype(np.int64)


def colorize(labels, palette=DRIVABLE_PALETTE,
             ignore_color: Sequence[int] = ERROR_COLORS["ignored"]) -> np.ndarray:
    """Label map -> RGB uint8. Labels outside [0, len(palette)) (e.g. an ignore
    value such as 255) are painted `ignore_color`."""
    pal = np.asarray(palette, dtype=np.uint8)
    lab = to_label_map(labels)
    out = np.zeros(lab.shape + (3,), dtype=np.uint8)
    valid = (lab >= 0) & (lab < len(pal))
    out[valid] = pal[lab[valid]]
    out[~valid] = np.asarray(ignore_color, dtype=np.uint8)
    return out


def overlay(image, labels, palette=DRIVABLE_PALETTE, alpha: float = 0.5,
            transparent_classes: Sequence[int] = (0,)) -> np.ndarray:
    """Alpha-blend the coloured label map onto `image`. Pixels whose class is in
    `transparent_classes` (default: background) and out-of-range/ignored pixels
    keep the original image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0,1], got {alpha}")
    img = _as_uint8_rgb(image)
    lab = to_label_map(labels)
    if lab.shape != img.shape[:2]:
        raise ValueError(f"labels {lab.shape} do not match image {img.shape[:2]}")
    pal = np.asarray(palette, dtype=np.uint8)
    color = colorize(lab, pal)
    paint = (lab >= 0) & (lab < len(pal)) & ~np.isin(lab, list(transparent_classes))
    out = img.astype(np.float32)
    out[paint] = (1.0 - alpha) * out[paint] + alpha * color[paint]
    return np.rint(out).astype(np.uint8)


def error_map(pred, target, positive_class: int = 1,
              ignore_index: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """TP/FP/FN map for one class. Returns (RGB uint8, {"tp","fp","fn"}).
    Positive-class IoU = tp / (tp + fp + fn). Pixels with target == ignore_index
    are excluded from the counts and painted gray."""
    p, t = to_label_map(pred), to_label_map(target)
    if p.shape != t.shape:
        raise ValueError(f"pred {p.shape} and target {t.shape} differ")
    valid = np.ones(t.shape, dtype=bool) if ignore_index is None else (t != ignore_index)
    pos_p = (p == positive_class) & valid
    pos_t = (t == positive_class) & valid
    tp, fp, fn = pos_p & pos_t, pos_p & ~pos_t, ~pos_p & pos_t
    out = np.zeros(t.shape + (3,), dtype=np.uint8)
    out[tp] = ERROR_COLORS["tp"]
    out[fp] = ERROR_COLORS["fp"]
    out[fn] = ERROR_COLORS["fn"]
    out[~valid] = ERROR_COLORS["ignored"]
    return out, {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())}


def hstack_images(images: Sequence[np.ndarray], gap: int = 4,
                  gap_color: Sequence[int] = (255, 255, 255)) -> np.ndarray:
    if not images:
        raise ValueError("no images to stack")
    imgs = [_as_uint8_rgb(i) for i in images]
    h = imgs[0].shape[0]
    if any(i.shape[0] != h for i in imgs):
        raise ValueError(f"all images must have the same height, got {[i.shape[0] for i in imgs]}")
    spacer = np.empty((h, gap, 3), dtype=np.uint8)
    spacer[:] = np.asarray(gap_color, dtype=np.uint8)
    parts = []
    for k, i in enumerate(imgs):
        if k and gap:
            parts.append(spacer)
        parts.append(i)
    return np.concatenate(parts, axis=1)


def make_panel(image, pred_da, pred_ll, gt_da=None, gt_ll=None, *,
               da_palette=DRIVABLE_PALETTE, ll_palette=LANE_PALETTE,
               alpha: float = 0.5, lane_alpha: float = 0.9,
               ignore_index: Optional[int] = None, gap: int = 4) -> np.ndarray:
    """[image | prediction] or, with ground truth,
    [image | prediction | ground truth | drivable error | lane error].
    Error maps compare class 1 only (use `overlay` directly for 3-class heads)."""
    if (gt_da is None) != (gt_ll is None):
        raise ValueError("provide both gt_da and gt_ll, or neither")
    img = _as_uint8_rgb(image)

    def drawn(da, ll):
        return overlay(overlay(img, da, da_palette, alpha), ll, ll_palette, lane_alpha)

    tiles = [img, drawn(pred_da, pred_ll)]
    if gt_da is not None:
        tiles.append(drawn(gt_da, gt_ll))
        tiles.append(error_map(pred_da, gt_da, ignore_index=ignore_index)[0])
        tiles.append(error_map(pred_ll, gt_ll, ignore_index=ignore_index)[0])
    return hstack_images(tiles, gap)


# ------------------------------------------------------- model-side utilities
def denormalize_image(x, mean: Optional[Sequence[float]] = None,
                      std: Optional[Sequence[float]] = None, bgr: bool = False) -> np.ndarray:
    """Model-input tensor (3,H,W)/(1,3,H,W), values ~[0,1] before normalization
    -> uint8 HxWx3 RGB. Inverse of `preprocess` (without the resize)."""
    a = _np(x).astype(np.float32)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3 or a.shape[0] != 3:
        raise ValueError(f"expected (3,H,W), got {a.shape}")
    if std is not None:
        a = a * np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    if mean is not None:
        a = a + np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    if bgr:
        a = a[::-1]
    a = np.clip(a, 0.0, 1.0) * 255.0
    return np.ascontiguousarray(np.rint(a.transpose(1, 2, 0)).astype(np.uint8))


def preprocess(image, size_hw: Optional[Tuple[int, int]] = None,
               mean: Optional[Sequence[float]] = None,
               std: Optional[Sequence[float]] = None, bgr: bool = False) -> torch.Tensor:
    """uint8 HxWx3 RGB -> float (1,3,H,W): scale to [0,1], optional bilinear
    resize, optional RGB->BGR flip, optional (x-mean)/std.
    ASSUMPTION: defaults (no mean/std, RGB) must be checked against Member 5's
    training pipeline."""
    img = _as_uint8_rgb(image)
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    if size_hw is not None and tuple(x.shape[-2:]) != tuple(size_hw):
        x = F.interpolate(x, size=tuple(size_hw), mode="bilinear", align_corners=False)
    if bgr:
        x = x.flip(1)
    if mean is not None:
        x = x - torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)
    if std is not None:
        x = x / torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
    return x


@torch.no_grad()
def predict(model: torch.nn.Module, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Run a two-head model on one image -> (drivable_labels, lane_labels),
    each int64 (H, W) at the input resolution."""
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected one image (1,3,H,W), got {tuple(x.shape)}")
    h, w = x.shape[-2:]
    if h % 8 or w % 8:
        raise ValueError(f"H and W must be divisible by 8, got {h}x{w}")
    p = next(model.parameters())
    was_training = model.training
    model.eval()
    try:
        out = model(x.to(device=p.device, dtype=p.dtype))
    finally:
        model.train(was_training)
    if isinstance(out, Mapping):
        out = (out["drivable"], out["lane"])
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise ValueError("model must return (drivable, lane)")
    return to_label_map(out[0]), to_label_map(out[1])


def load_checkpoint_into(model: torch.nn.Module, path, device="cpu",
                         weights_only: bool = True) -> torch.nn.Module:
    """Load Member 2-style checkpoints ({"model_state_dict": ...}) or a raw
    state dict. Strict loading: shape/key mismatches raise."""
    state = torch.load(path, map_location=device, weights_only=weights_only)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise ValueError("checkpoint does not contain a state dict")
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    return model


# ------------------------------------------------------------------------ I/O
def load_image(path) -> np.ndarray:
    from matplotlib import image as mpimg
    a = mpimg.imread(str(path))
    if a.dtype != np.uint8:
        a = np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return np.ascontiguousarray(a[..., :3])


def save_image(array: np.ndarray, path) -> None:
    from matplotlib import image as mpimg
    a = _as_uint8_rgb(array)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(str(path), a)


# ------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    from evaluation.benchmark import MODEL_NAMES, build_model

    ap = argparse.ArgumentParser(description="Predict and visualize one image")
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--trust-checkpoint", action="store_true",
                    help="torch.load(weights_only=False); only for files you created")
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", default="results/prediction.png")
    ap.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=None,
                    help="default: 360 640 for twinlitenet, 384 640 for TwinLiteNet+")
    ap.add_argument("--mean", type=float, nargs=3, default=None)
    ap.add_argument("--std", type=float, nargs=3, default=None)
    ap.add_argument("--bgr", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    size = tuple(a.size) if a.size else ((360, 640) if a.model == "twinlitenet" else (384, 640))
    model = build_model(a.model)
    if a.checkpoint:
        load_checkpoint_into(model, a.checkpoint, "cpu", weights_only=not a.trust_checkpoint)
    else:
        warnings.warn("no --checkpoint given: random weights, predictions are meaningless")
    model = model.to(a.device).eval()

    x = preprocess(load_image(a.image), size, a.mean, a.std, a.bgr)
    da, ll = predict(model, x)
    shown = denormalize_image(x, a.mean, a.std, a.bgr)
    save_image(make_panel(shown, da, ll, alpha=a.alpha), a.output)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()