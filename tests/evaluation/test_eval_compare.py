import csv

import pytest

from evaluation.compare_models import (build_summary, pick_row, to_csv,
                                       to_markdown)

A = pytest.approx


def _row(model, device, fps, precision="fp32", fused=False, bs=1, oom=False):
    return {"model": model, "device": device, "precision": precision, "fused": fused,
            "batch_size": bs, "oom": oom, "fps": fps,
            "latency_ms": None if oom else {"mean": bs * 1000.0 / fps}}


def _bench(with_gpu=True):
    rows = [_row("twinlitenet_plus_nano", "cpu", 10.0)]
    if with_gpu:
        rows += [_row("twinlitenet_plus_nano", "cuda", 50.0),
                 _row("twinlitenet_plus_nano", "cuda", 80.0, precision="fp16")]
    models = {"twinlitenet_plus_nano": {"params": 30000, "macs": 0.5e9,
                                        "size_fp32_mib": 0.11, "size_fp16_mib": 0.06}}
    return {"meta": {"cpu": "x", "torch_threads": 4, "cuda_device": "GPU" if with_gpu else None,
                     "config": {"input_hw": [384, 640]}},
            "models": models, "rows": rows}


def test_pick_row_filters_and_skips_oom():
    rows = [_row("m", "cpu", 5.0, oom=True), _row("m", "cpu", 7.0, fused=True)]
    assert pick_row(rows, "m", "cpu", 1) is None
    assert pick_row(rows, "m", "cpu", 1, fused=True)["fps"] == 7.0


def test_summary_speedup_and_units():
    s = build_summary(_bench(), {"twinlitenet_plus_nano": {"drivable_mIoU": 0.873, "lane_IoU": 0.233}})[0]
    assert s["speedup"] == A(5.0)                 # 50 / 10
    assert s["cpu_ms"] == A(100.0) and s["gpu_ms"] == A(20.0)
    assert s["gpu_fp16_fps"] == A(80.0)
    assert s["macs_g"] == A(0.5)
    assert s["da_miou"] == A(87.3) and s["lane_iou"] == A(23.3)   # fraction -> %
    assert s["paper_macs_g"] == A(0.57) and s["paper_da_miou"] == A(87.3)


def test_partial_results_without_gpu_or_accuracy():
    s = build_summary(_bench(with_gpu=False))[0]
    assert s["gpu_fps"] is None and s["speedup"] is None and s["da_miou"] is None
    md = to_markdown([s], _bench(False)["meta"], 1, False)
    assert "| twinlitenet_plus_nano |" in md and "-x" in md


def test_csv_roundtrip(tmp_path):
    s = build_summary(_bench())
    p = tmp_path / "c.csv"
    to_csv(s, p)
    rows = list(csv.DictReader(p.open()))
    assert rows[0]["model"] == "twinlitenet_plus_nano" and float(rows[0]["speedup"]) == A(5.0)