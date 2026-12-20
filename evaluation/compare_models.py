"""
Build comparison tables/plots for TwinLiteNet vs TwinLiteNet+ from
results/benchmark.json (+ optional results/accuracy.json).

    python -m evaluation.compare_models
    python -m evaluation.compare_models --batch-size 1 --fused

accuracy.json format (all keys optional per model):
    {"twinlitenet": {"drivable_mIoU": 0.913, "lane_IoU": 0.311}, ...}
Values are fractions in [0, 1]; they are printed as percentages.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reported in the TwinLiteNet (arXiv 2307.10705v5) and TwinLiteNet+
# (arXiv 2403.16958v5) papers. Accuracy in %, MACs in G ("FLOPs" in the
# papers), FPS from PyTorch FP32 on an RTX A5000 (not comparable to this
# machine). TwinLiteNet FPS is the TorchScript/re-parameterized figure.
PAPER_REFERENCE: Dict[str, dict] = {
    "twinlitenet":             {"params": 0.44e6, "macs_g": 3.9,   "da_miou": 91.3, "lane_iou": 31.1, "fps": 415},
    "twinlitenet_plus_nano":   {"params": 0.03e6, "macs_g": 0.57,  "da_miou": 87.3, "lane_iou": 23.3, "fps": 237},
    "twinlitenet_plus_small":  {"params": 0.12e6, "macs_g": 1.40,  "da_miou": 90.6, "lane_iou": 29.3, "fps": 178},
    "twinlitenet_plus_medium": {"params": 0.48e6, "macs_g": 4.63,  "da_miou": 92.0, "lane_iou": 32.3, "fps": 138},
    "twinlitenet_plus_large":  {"params": 1.94e6, "macs_g": 17.58, "da_miou": 92.9, "lane_iou": 34.2, "fps": 109},
}


def load_json(path) -> dict:
    return json.loads(Path(path).read_text())


def pick_row(rows: Sequence[dict], model: str, device: str, batch_size: int,
             precision: str = "fp32", fused: bool = False) -> Optional[dict]:
    for r in rows:
        if (r["model"] == model and r["device"] == device and r["batch_size"] == batch_size
                and r["precision"] == precision and bool(r["fused"]) == fused
                and not r.get("oom") and r.get("latency_ms")):
            return r
    return None


def _pct(frac) -> Optional[float]:
    return None if frac is None else 100.0 * frac


def build_summary(bench: dict, accuracy: Optional[dict] = None,
                  batch_size: int = 1, fused: bool = False) -> List[dict]:
    accuracy = accuracy or {}
    out = []
    for name, info in bench["models"].items():
        ref = PAPER_REFERENCE.get(name, {})
        acc = accuracy.get(name, {})
        cpu = pick_row(bench["rows"], name, "cpu", batch_size, fused=fused)
        gpu = pick_row(bench["rows"], name, "cuda", batch_size, fused=fused)
        gpu16 = pick_row(bench["rows"], name, "cuda", batch_size, precision="fp16", fused=fused)
        out.append({
            "model": name,
            "params": info["params"],
            "macs_g": info["macs"] / 1e9 if info.get("macs") else None,
            "size_fp32_mib": info["size_fp32_mib"],
            "size_fp16_mib": info["size_fp16_mib"],
            "cpu_ms": cpu["latency_ms"]["mean"] if cpu else None,
            "cpu_fps": cpu["fps"] if cpu else None,
            "gpu_ms": gpu["latency_ms"]["mean"] if gpu else None,
            "gpu_fps": gpu["fps"] if gpu else None,
            "gpu_fp16_fps": gpu16["fps"] if gpu16 else None,
            "speedup": (gpu["fps"] / cpu["fps"]) if (cpu and gpu) else None,
            "da_miou": _pct(acc.get("drivable_mIoU")),
            "lane_iou": _pct(acc.get("lane_IoU")),
            "paper_params": ref.get("params"),
            "paper_macs_g": ref.get("macs_g"),
            "paper_da_miou": ref.get("da_miou"),
            "paper_lane_iou": ref.get("lane_iou"),
            "paper_fps": ref.get("fps"),
        })
    return out


def _f(v, spec=".2f") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return format(v, spec)


def to_markdown(summary: Sequence[dict], meta: dict, batch_size: int, fused: bool) -> str:
    dev = meta.get("cuda_device") or "no GPU"
    lines = [
        f"Benchmark: batch {batch_size}, FP32, {'fused' if fused else 'unfused'} Conv+BN, "
        f"{meta.get('input_hw', meta.get('config', {}).get('input_hw'))} input. "
        f"CPU: {meta.get('cpu')} ({meta.get('torch_threads')} threads). GPU: {dev}.",
        "",
        "| Model | Params | MACs (G) | CPU ms | CPU img/s | GPU ms | GPU img/s | GPU FP16 img/s "
        "| GPU/CPU | DA mIoU % (ours / paper) | Lane IoU % (ours / paper) | Paper MACs (G) | Paper FPS* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['model']} | {s['params']:,} | {_f(s['macs_g'])} | {_f(s['cpu_ms'])} | {_f(s['cpu_fps'], '.1f')} "
            f"| {_f(s['gpu_ms'])} | {_f(s['gpu_fps'], '.1f')} | {_f(s['gpu_fp16_fps'], '.1f')} "
            f"| {_f(s['speedup'], '.1f')}x | {_f(s['da_miou'], '.1f')} / {_f(s['paper_da_miou'], '.1f')} "
            f"| {_f(s['lane_iou'], '.1f')} / {_f(s['paper_lane_iou'], '.1f')} "
            f"| {_f(s['paper_macs_g'])} | {_f(s['paper_fps'], '.0f')} |")
    lines += ["", "*Paper FPS was measured on an RTX A5000 and is not comparable to this machine. "
              "`-` means not measured. Accuracy columns show `-` until real BDD100K evaluation is run."]
    return "\n".join(lines)


def to_csv(summary: Sequence[dict], path) -> None:
    if not summary:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        warnings.warn("matplotlib not available; skipping plots")
        return None


def plot_pareto(summary: Sequence[dict], path) -> bool:
    """Accuracy vs MACs. Uses measured accuracy when present, else paper values."""
    plt = _plt()
    if plt is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, pkey, title in ((axes[0], "da_miou", "paper_da_miou", "Drivable area mIoU (%)"),
                                 (axes[1], "lane_iou", "paper_lane_iou", "Lane IoU (%)")):
        for s in summary:
            x = s["macs_g"]
            if x is None:
                continue
            if s[key] is not None:
                ax.scatter(x, s[key], marker="o", color="tab:blue")
                ax.annotate(s["model"].replace("twinlitenet", "TLN"), (x, s[key]), fontsize=7)
            if s[pkey] is not None:
                ax.scatter(x, s[pkey], marker="x", color="tab:gray")
        ax.set_xscale("log")
        ax.set_xlabel("MACs (G, log)")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
    axes[0].scatter([], [], marker="o", color="tab:blue", label="measured")
    axes[0].scatter([], [], marker="x", color="tab:gray", label="paper")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_cpu_vs_gpu(summary: Sequence[dict], path) -> bool:
    plt = _plt()
    if plt is None:
        return False
    rows = [s for s in summary if s["cpu_fps"] and s["gpu_fps"]]
    if not rows:
        warnings.warn("no model has both CPU and GPU rows; skipping CPU-vs-GPU plot")
        return False
    names = [s["model"].replace("twinlitenet", "TLN") for s in rows]
    xs = range(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([x - 0.2 for x in xs], [s["cpu_fps"] for s in rows], 0.4, label="CPU FP32")
    ax.bar([x + 0.2 for x in xs], [s["gpu_fps"] for s in rows], 0.4, label="GPU FP32")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("images / s (log)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Compare TwinLiteNet / TwinLiteNet+ results")
    ap.add_argument("--benchmark", default="results/benchmark.json")
    ap.add_argument("--accuracy", default="results/accuracy.json")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args(argv)

    bench = load_json(a.benchmark)
    acc_path = Path(a.accuracy)
    accuracy = load_json(acc_path) if acc_path.exists() else None
    if accuracy is None:
        print(f"[info] {acc_path} not found; accuracy columns will be empty (paper values shown)")

    summary = build_summary(bench, accuracy, a.batch_size, a.fused)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(summary, bench["meta"], a.batch_size, a.fused)
    (out / "comparison.md").write_text(md)
    to_csv(summary, out / "comparison.csv")
    plot_pareto(summary, out / "pareto.png")
    plot_cpu_vs_gpu(summary, out / "cpu_vs_gpu.png")
    print(md)


if __name__ == "__main__":
    main()