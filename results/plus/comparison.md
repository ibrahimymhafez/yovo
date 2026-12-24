Benchmark: batch 1, FP32, unfused Conv+BN, [384, 640] input. CPU: x86_64 (6 threads). GPU: NVIDIA GeForce RTX 3050 Laptop GPU.

| Model | Params | MACs (G) | CPU ms | CPU img/s | GPU ms | GPU img/s | GPU FP16 img/s | GPU/CPU | DA mIoU % (ours / paper) | Lane IoU % (ours / paper) | Paper MACs (G) | Paper FPS* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| twinlitenet | 439,633 | 4.51 | 87.37 | 11.4 | 9.90 | 101.0 | 140.8 | 8.8x | - / 91.3 | - / 31.1 | 3.90 | 415 |
| twinlitenet_plus_nano | 30,055 | 0.35 | 17.68 | 56.6 | 4.84 | 206.7 | 175.6 | 3.7x | - / 87.3 | - / 23.3 | 0.57 | 237 |
| twinlitenet_plus_small | 119,410 | 1.27 | 32.81 | 30.5 | 6.41 | 155.9 | 133.7 | 5.1x | - / 90.6 | - / 29.3 | 1.40 | 178 |
| twinlitenet_plus_medium | 474,655 | 4.39 | 65.52 | 15.3 | 10.20 | 98.0 | 113.0 | 6.4x | - / 92.0 | - / 32.3 | 4.63 | 138 |
| twinlitenet_plus_large | 1,935,532 | 17.10 | 207.15 | 4.8 | 23.48 | 42.6 | 60.6 | 8.8x | - / 92.9 | - / 34.2 | 17.58 | 109 |

*Paper FPS was measured on an RTX A5000 and is not comparable to this machine. `-` means not measured. Accuracy columns show `-` until real BDD100K evaluation is run.