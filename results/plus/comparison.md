Benchmark: batch 1, FP32, unfused Conv+BN, [384, 640] input. CPU: x86_64 (6 threads). GPU: NVIDIA GeForce RTX 3050 Laptop GPU.

| Model | Params | MACs (G) | CPU ms | CPU img/s | GPU ms | GPU img/s | GPU FP16 img/s | GPU/CPU | DA mIoU % (ours / paper) | Lane IoU % (ours / paper) | Paper MACs (G) | Paper FPS* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| twinlitenet_plus_nano | 30,055 | 0.35 | 23.50 | 42.6 | 5.01 | 199.6 | 159.9 | 4.7x | - / 87.3 | - / 23.3 | 0.57 | 237 |
| twinlitenet_plus_small | 119,410 | 1.27 | 34.92 | 28.6 | 6.60 | 151.6 | 123.4 | 5.3x | - / 90.6 | - / 29.3 | 1.40 | 178 |
| twinlitenet_plus_medium | 474,655 | 4.39 | 85.88 | 11.6 | 10.27 | 97.3 | 104.2 | 8.4x | - / 92.0 | - / 32.3 | 4.63 | 138 |
| twinlitenet_plus_large | 1,935,532 | 17.10 | 232.58 | 4.3 | 24.20 | 41.3 | 58.8 | 9.6x | - / 92.9 | - / 34.2 | 17.58 | 109 |

*Paper FPS was measured on an RTX A5000 and is not comparable to this machine. `-` means not measured. Accuracy columns show `-` until real BDD100K evaluation is run.