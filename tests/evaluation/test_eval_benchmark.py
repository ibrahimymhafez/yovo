import pytest
import torch
import torch.nn as nn

from evaluation.benchmark import (BenchConfig, build_model, fuse_conv_bn,
                                  fusion_rel_error, gpu_vs_cpu, latency_stats,
                                  resolve_devices, run_benchmark, time_forward)
from evaluation.metrics import count_parameters

A = pytest.approx
HW = (64, 96)


def _randomize_bn(model):
    g = torch.Generator().manual_seed(0)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            c = m.num_features
            m.running_mean.copy_(torch.randn(c, generator=g))
            m.running_var.copy_(torch.rand(c, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(c, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(c, generator=g) * 0.1)


def _bn_channels(model):
    return sum(m.num_features for m in model.modules() if isinstance(m, nn.BatchNorm2d))


def test_latency_stats_hand_values():
    s = latency_stats([1, 2, 3, 4, 5])
    assert s["mean"] == A(3.0) and s["p50"] == A(3.0) and s["p95"] == A(4.8)
    assert s["min"] == 1 and s["max"] == 5
    assert s["std"] == A(2.5 ** 0.5)          # sample std
    assert latency_stats([7.0])["std"] == 0.0


def test_time_forward_returns_one_entry_per_iter():
    t = time_forward(nn.Identity(), torch.zeros(1), warmup=2, iters=5)
    assert len(t) == 5 and all(v >= 0 for v in t)


def test_build_model_rejects_unknown():
    with pytest.raises(ValueError):
        build_model("nope")


@pytest.mark.parametrize("name", ["twinlitenet", "twinlitenet_plus_nano"])
def test_fusion_is_numerically_equivalent_and_non_destructive(name):
    orig = build_model(name)
    _randomize_bn(orig)
    orig.eval()
    bn_before = _bn_channels(orig)
    fused, n = fuse_conv_bn(orig)
    assert n > 0
    assert _bn_channels(orig) == bn_before              # original untouched
    assert fusion_rel_error(orig, fused, HW) < 1e-3
    # each fused pair removes BN (2C params) and adds a conv bias (C params)
    removed = bn_before - _bn_channels(fused)
    assert count_parameters(orig) - count_parameters(fused) == removed


def test_resolve_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert [d.type for d in resolve_devices("cpu")] == ["cpu"]
    with pytest.warns(UserWarning):
        assert [d.type for d in resolve_devices("both")] == ["cpu"]
    with pytest.raises(RuntimeError):
        resolve_devices("cuda")
    with pytest.raises(ValueError):
        resolve_devices("tpu")


def test_gpu_vs_cpu_speedup():
    base = dict(model="m", fused=False, batch_size=1, precision="fp32")
    rows = [dict(base, device="cpu", fps=10.0), dict(base, device="cuda", fps=50.0),
            dict(base, device="cuda", precision="fp16", fps=99.0)]
    out = gpu_vs_cpu(rows)
    assert len(out) == 1 and out[0]["speedup"] == A(5.0)


def test_run_benchmark_cpu_smoke():
    cfg = BenchConfig(models=("twinlitenet_plus_nano",), devices="cpu",
                      precisions=("fp32", "fp16"), batch_sizes=(1, 2), fuse="both",
                      input_hw=HW, warmup=1, iters=2, cpu_warmup=1, cpu_iters=2)
    res = run_benchmark(cfg)
    rows = res["rows"]
    assert len(rows) == 4                                # fp16 skipped on CPU
    for r in rows:
        assert r["fps"] == A(r["batch_size"] * 1000.0 / r["latency_ms"]["mean"])
    plain = next(r for r in rows if not r["fused"])
    fused = next(r for r in rows if r["fused"])
    assert fused["params"] < plain["params"]
    info = res["models"]["twinlitenet_plus_nano"]
    assert info["size_fp16_mib"] == A(info["size_fp32_mib"] / 2)
    assert info["fusion_rel_err"] is not None and info["fusion_rel_err"] < 1e-3