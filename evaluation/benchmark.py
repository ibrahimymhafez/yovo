"""
Cost benchmark for TwinLiteNet / TwinLiteNet+ on CPU and GPU.

Measures parameters, MACs, model size, latency (mean/std/p50/p95) and
throughput per batch size, optionally with Conv+BN fusion and FP16 (GPU).
Random weights are used: latency does not depend on trained values.

Run from the repo root:
    python -m evaluation.benchmark --devices both --fuse both
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import statistics
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import count_macs, count_parameters

MODEL_NAMES = [
    "twinlitenet",
    "twinlitenet_plus_nano",
    "twinlitenet_plus_small",
    "twinlitenet_plus_medium",
    "twinlitenet_plus_large",
]
MIB = 1024 ** 2


# --------------------------------------------------------------------- models
def build_model(name: str) -> nn.Module:
    if name == "twinlitenet":
        from models.twinlitenet.model import TwinLiteNet
        return TwinLiteNet()
    if name.startswith("twinlitenet_plus_"):
        from models.twinlitenet_plus.model import TwinLiteNetPlus
        return TwinLiteNetPlus(name.rsplit("_", 1)[1])
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


@torch.no_grad()
def fuse_conv_bn(model: nn.Module) -> Tuple[nn.Module, int]:
    """Return (fused deep copy, number of fused pairs).

    Fuses (a) modules exposing `.conv` (plain nn.Conv2d) and `.bn`
    (BatchNorm2d), which is the CBR / ConvBatchnormRelu pattern, and
    (b) adjacent Conv2d, BatchNorm2d entries in nn.Sequential. The BN is
    replaced by Identity so the original forward code still runs.
    """
    fused = copy.deepcopy(model).eval()
    n = 0
    for module in list(fused.modules()):
        conv = getattr(module, "conv", None)
        bn = getattr(module, "bn", None)
        if type(conv) is nn.Conv2d and isinstance(bn, nn.BatchNorm2d):
            module.conv = fuse_conv_bn_eval(conv, bn)
            module.bn = nn.Identity()
            n += 1
        if isinstance(module, nn.Sequential):
            keys = list(module._modules.keys())
            for k1, k2 in zip(keys, keys[1:]):
                a, b = module._modules[k1], module._modules[k2]
                if type(a) is nn.Conv2d and isinstance(b, nn.BatchNorm2d):
                    module._modules[k1] = fuse_conv_bn_eval(a, b)
                    module._modules[k2] = nn.Identity()
                    n += 1
    return fused, n


@torch.no_grad()
def fusion_rel_error(original: nn.Module, fused: nn.Module,
                     input_hw: Tuple[int, int], seed: int = 0) -> float:
    """Max abs output difference / max abs reference output (CPU, FP32)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 3, *input_hw, generator=g)
    ref = original.eval()(x)
    out = fused.eval()(x)
    err = max((a - b).abs().max().item() for a, b in zip(ref, out))
    scale = max(a.abs().max().item() for a in ref)
    return err / max(scale, 1e-12)


# --------------------------------------------------------------------- timing
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_forward(model: nn.Module, x: torch.Tensor, warmup: int, iters: int) -> List[float]:
    """Per-call latency in ms, synchronized before and after every call."""
    for _ in range(warmup):
        model(x)
    _sync(x.device)
    times = []
    for _ in range(iters):
        _sync(x.device)
        t0 = time.perf_counter()
        model(x)
        _sync(x.device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q / 100.0 * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def latency_stats(times_ms: Sequence[float]) -> Dict[str, float]:
    s = sorted(times_ms)
    return {
        "mean": statistics.fmean(s),
        "std": statistics.stdev(s) if len(s) > 1 else 0.0,
        "min": s[0],
        "p50": _percentile(s, 50),
        "p95": _percentile(s, 95),
        "max": s[-1],
    }


# -------------------------------------------------------------------- config
@dataclass
class BenchConfig:
    models: Sequence[str] = tuple(MODEL_NAMES)
    devices: str = "both"                 # cpu | cuda | both
    precisions: Sequence[str] = ("fp32", "fp16")   # fp16 runs on CUDA only
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16)
    fuse: str = "no"                      # no | yes | both
    input_hw: Tuple[int, int] = (384, 640)
    warmup: int = 10
    iters: int = 50
    cpu_warmup: int = 3
    cpu_iters: int = 20
    cpu_max_batch: int = 4
    threads: Optional[int] = None
    seed: int = 0


def resolve_devices(spec: str) -> List[torch.device]:
    cuda_ok = torch.cuda.is_available()
    if spec == "cpu":
        return [torch.device("cpu")]
    if spec == "cuda":
        if not cuda_ok:
            raise RuntimeError("--devices cuda requested but CUDA is not available")
        return [torch.device("cuda")]
    if spec == "both":
        if not cuda_ok:
            warnings.warn("CUDA not available; benchmarking CPU only")
            return [torch.device("cpu")]
        return [torch.device("cpu"), torch.device("cuda")]
    raise ValueError(f"devices must be cpu|cuda|both, got {spec!r}")


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine()


def _bench_batch(model, device, dtype, batch, hw, warmup, iters, seed):
    torch.manual_seed(seed)
    x = torch.randn(batch, 3, *hw, device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        times = time_forward(model, x, warmup, iters)
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            return None, None
        raise
    peak = None
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / MIB
    return times, peak


# ----------------------------------------------------------------------- main
def run_benchmark(cfg: BenchConfig) -> Dict[str, object]:
    for p in cfg.precisions:
        if p not in ("fp32", "fp16"):
            raise ValueError(f"precision must be fp32 or fp16, got {p!r}")
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    devices = resolve_devices(cfg.devices)
    fused_modes = {"no": [False], "yes": [True], "both": [False, True]}[cfg.fuse]

    models_info: Dict[str, dict] = {}
    rows: List[dict] = []

    for name in cfg.models:
        base = build_model(name).eval()
        params = count_parameters(base)
        try:
            macs = count_macs(base, (1, 3, *cfg.input_hw), "cpu")
        except Exception as exc:  # flop counter may not support every op
            warnings.warn(f"MAC counting failed for {name}: {exc}")
            macs = None
        info = {
            "params": params,
            "macs": macs,
            "size_fp32_mib": params * 4 / MIB,
            "size_fp16_mib": params * 2 / MIB,
            "fusion_rel_err": None,
            "fused_pairs": None,
        }
        models_info[name] = info

        for device in devices:
            for precision in cfg.precisions:
                if precision == "fp16" and device.type == "cpu":
                    continue
                dtype = torch.float16 if precision == "fp16" else torch.float32
                for fused in fused_modes:
                    if fused:
                        model, n_fused = fuse_conv_bn(base)
                        if info["fusion_rel_err"] is None:
                            info["fusion_rel_err"] = fusion_rel_error(base, model, cfg.input_hw)
                            info["fused_pairs"] = n_fused
                    else:
                        model = copy.deepcopy(base).eval()
                    variant_params = count_parameters(model)
                    model = model.to(device)
                    if precision == "fp16":
                        model = model.half()

                    on_cpu = device.type == "cpu"
                    warmup = cfg.cpu_warmup if on_cpu else cfg.warmup
                    iters = cfg.cpu_iters if on_cpu else cfg.iters
                    for bs in cfg.batch_sizes:
                        if on_cpu and bs > cfg.cpu_max_batch:
                            continue
                        times, peak = _bench_batch(model, device, dtype, bs,
                                                   cfg.input_hw, warmup, iters, cfg.seed)
                        row = {
                            "model": name,
                            "device": device.type,
                            "device_name": _device_name(device),
                            "precision": precision,
                            "fused": fused,
                            "batch_size": bs,
                            "params": variant_params,
                            "oom": times is None,
                            "latency_ms": None,
                            "fps": None,
                            "peak_mem_mib": peak,
                        }
                        if times is not None:
                            stats = latency_stats(times)
                            row["latency_ms"] = stats
                            row["fps"] = bs * 1000.0 / stats["mean"]
                        rows.append(row)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "config": asdict(cfg),
        "note": "MACs = multiply-accumulates (papers' 'FLOPs'); latency is per "
                "synchronized call; random weights.",
    }
    return {"meta": meta, "models": models_info, "rows": rows}


# ------------------------------------------------------------------- reporting
def gpu_vs_cpu(rows: Sequence[dict]) -> List[dict]:
    """FP32 GPU/CPU throughput ratio for matching (model, fused, batch)."""
    cpu = {(r["model"], r["fused"], r["batch_size"]): r["fps"]
           for r in rows if r["device"] == "cpu" and r["precision"] == "fp32" and r["fps"]}
    out = []
    for r in rows:
        if r["device"] != "cuda" or r["precision"] != "fp32" or not r["fps"]:
            continue
        key = (r["model"], r["fused"], r["batch_size"])
        if key in cpu:
            out.append({"model": r["model"], "fused": r["fused"],
                        "batch_size": r["batch_size"], "cpu_fps": cpu[key],
                        "gpu_fps": r["fps"], "speedup": r["fps"] / cpu[key]})
    return out


def format_table(result: Dict[str, object]) -> str:
    lines = []
    hdr = (f"{'model':<24}{'dev':<5}{'prec':<5}{'fuse':<5}{'bs':>3}"
           f"{'mean ms':>10}{'p95 ms':>10}{'img/s':>10}{'peak MiB':>10}")
    lines += [hdr, "-" * len(hdr)]
    for r in result["rows"]:
        if r["oom"]:
            lines.append(f"{r['model']:<24}{r['device']:<5}{r['precision']:<5}"
                         f"{'y' if r['fused'] else 'n':<5}{r['batch_size']:>3}   OOM")
            continue
        peak = f"{r['peak_mem_mib']:.0f}" if r["peak_mem_mib"] is not None else "-"
        lines.append(f"{r['model']:<24}{r['device']:<5}{r['precision']:<5}"
                     f"{'y' if r['fused'] else 'n':<5}{r['batch_size']:>3}"
                     f"{r['latency_ms']['mean']:>10.2f}{r['latency_ms']['p95']:>10.2f}"
                     f"{r['fps']:>10.1f}{peak:>10}")
    sp = gpu_vs_cpu(result["rows"])
    if sp:
        lines += ["", "GPU vs CPU (FP32)", f"{'model':<24}{'fuse':<5}{'bs':>3}"
                  f"{'cpu img/s':>11}{'gpu img/s':>11}{'speedup':>9}"]
        for s in sp:
            lines.append(f"{s['model']:<24}{'y' if s['fused'] else 'n':<5}{s['batch_size']:>3}"
                         f"{s['cpu_fps']:>11.1f}{s['gpu_fps']:>11.1f}{s['speedup']:>8.1f}x")
    lines += ["", "Model complexity"]
    for n, i in result["models"].items():
        macs = f"{i['macs'] / 1e9:.2f}G" if i["macs"] else "n/a"
        fe = f", fusion rel.err {i['fusion_rel_err']:.2e}" if i["fusion_rel_err"] is not None else ""
        lines.append(f"{n:<24}{i['params']:>10,d} params  {macs:>8} MACs  "
                     f"{i['size_fp32_mib']:.2f}/{i['size_fp16_mib']:.2f} MiB fp32/fp16{fe}")
    return "\n".join(lines)


def _csv_ints(s: str) -> List[int]:
    return [int(v) for v in s.split(",") if v]


def main(argv=None) -> None:
    d = BenchConfig()
    ap = argparse.ArgumentParser(description="TwinLiteNet / TwinLiteNet+ cost benchmark")
    ap.add_argument("--models", default="all", help="comma list or 'all'")
    ap.add_argument("--devices", default=d.devices, choices=["cpu", "cuda", "both"])
    ap.add_argument("--precisions", default="fp32,fp16")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16")
    ap.add_argument("--fuse", default=d.fuse, choices=["no", "yes", "both"])
    ap.add_argument("--input-size", type=int, nargs=2, default=list(d.input_hw), metavar=("H", "W"))
    ap.add_argument("--warmup", type=int, default=d.warmup)
    ap.add_argument("--iters", type=int, default=d.iters)
    ap.add_argument("--cpu-warmup", type=int, default=d.cpu_warmup)
    ap.add_argument("--cpu-iters", type=int, default=d.cpu_iters)
    ap.add_argument("--cpu-max-batch", type=int, default=d.cpu_max_batch)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--output", default="results/benchmark.json")
    a = ap.parse_args(argv)

    cfg = BenchConfig(
        models=MODEL_NAMES if a.models == "all" else [m for m in a.models.split(",") if m],
        devices=a.devices,
        precisions=[p for p in a.precisions.split(",") if p],
        batch_sizes=_csv_ints(a.batch_sizes),
        fuse=a.fuse,
        input_hw=tuple(a.input_size),
        warmup=a.warmup, iters=a.iters,
        cpu_warmup=a.cpu_warmup, cpu_iters=a.cpu_iters,
        cpu_max_batch=a.cpu_max_batch, threads=a.threads, seed=a.seed,
    )
    result = run_benchmark(cfg)
    print(format_table(result))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()