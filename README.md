# YOVO: Lightweight Driving Scene Segmentation

YOVO is a PyTorch implementation and evaluation workspace for **TwinLiteNet** and **TwinLiteNet+**, two lightweight multi-task networks for simultaneous **drivable-area segmentation** and **lane-line segmentation** in autonomous-driving images.

The repository includes model implementations, BDD100K data loaders and mask preparation utilities, training and validation pipelines, architecture tests, inference visualization helpers, and benchmark/evaluation scripts.

## Visual Results

The sample images below compare a full TwinLiteNet-style prediction against the TwinLiteNet+ result. The yellow overlay represents the detected lane-line region.

### TwinLiteNet

![TwinLiteNet drivable area and lane prediction](results/images/out.jpg)

### TwinLiteNet+

![TwinLiteNet+ drivable area and lane prediction](results/images/outplus.jpg)

## Models

| Model | Design | Outputs | Parameters |
|---|---|---|---:|
| TwinLiteNet | ESPNet-C encoder, dual attention, and independent decoders | Drivable area + lane line | 439,633 |
| TwinLiteNet+ Nano | Compact PCAA-based multi-task architecture | Drivable area + lane line | 30,055 |
| TwinLiteNet+ Small | Small PCAA-based architecture | Drivable area + lane line | 119,410 |
| TwinLiteNet+ Medium | Medium PCAA-based architecture | Drivable area + lane line | 474,655 |
| TwinLiteNet+ Large | Large PCAA-based architecture | Drivable area + lane line | 1,935,532 |

TwinLiteNet expects RGB inputs whose height and width are divisible by 8. The TwinLiteNet+ implementation supports `nano`, `small`, `medium`, and `large` configurations and expects RGB `NCHW` tensors.

## Repository Layout

```text
configs/                    TwinLiteNet training configuration
data/                       BDD100K setup and annotation guidance
docs/                       Architecture and implementation documentation
evaluation/                 Metrics, benchmarking, comparison, and visualization
inference/                  Prediction visualization utilities
models/
  twinlitenet/              TwinLiteNet implementation, losses, loaders, training
  twinlitenet_plus/         TwinLiteNet+ implementation and training pipeline
notebooks/                  Dataset exploration and training notebooks
results/                    Checkpoints, metrics, comparisons, and result images
scripts/                    Dataset preparation utilities
tests/                      Architecture, data, training, and evaluation tests
```

## Installation

Python 3.9 or newer is recommended.

```bash
git clone https://github.com/ibrahimymhafez/yovo.git
cd yovo

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 -m pip install numpy matplotlib pillow pytest
```

PyTorch must be installed with the appropriate CUDA build if GPU acceleration is needed.

## Dataset Setup

The project uses BDD100K. Download the 100K images, drivable-area masks, and labels, then place them under `data/bdd100k` or point the loaders to a different location with `BDD100K_ROOT`.

```bash
export BDD100K_ROOT=/absolute/path/to/bdd100k
python scripts/prepare_bdd100k_lanes.py \
  --labels-dir "$BDD100K_ROOT/labels" \
  --out-dir "$BDD100K_ROOT/lane_line_annotations"
```

See [data/README.md](data/README.md) for the supported directory layouts and mask formats.

## Quick Inference

TwinLiteNet:

```python
import torch
from models.twinlitenet.model import TwinLiteNet

model = TwinLiteNet().eval()
image = torch.randn(1, 3, 360, 640)

drivable_area, lane_line = model(image)
print(drivable_area.shape, lane_line.shape)
```

TwinLiteNet+:

```python
import torch
from models.twinlitenet_plus import TwinLiteNetPlus

model = TwinLiteNetPlus(config="nano").eval()
image = torch.randn(1, 3, 384, 640)

drivable_area, lane_line = model(image)
print(drivable_area.shape, lane_line.shape)
```

Prediction overlays and error-map panels can be generated with [inference/visualize.py](inference/visualize.py).

## Training

Smoke-test the TwinLiteNet training loop without downloading BDD100K:

```bash
python3 -m models.twinlitenet.train \
  --synthetic \
  --max-epochs 2 \
  --batch-size 2
```

Train TwinLiteNet+ on BDD100K:

```bash
python3 -m models.twinlitenet_plus.train \
  --config nano \
  --data-root "$BDD100K_ROOT"
```

Training outputs include the best and last checkpoints, a training log, and epoch metrics under `results/`.

## Testing

Run the complete test suite:

```bash
python3 -m pytest -q
```

Run focused architecture tests:

```bash
python3 -m pytest -q tests/twinlitenet
python3 -m pytest -q tests/twinlitenet_plus
```

## Benchmarks

The repository's local benchmark at `640 x 384` input resolution was produced with batch size 1 and FP32 unfused Conv+BN operations.

| Model | Params | MACs | CPU ms | CPU img/s | GPU ms | GPU img/s | GPU FP16 img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| TwinLiteNet | 439,633 | 4.51 G | 87.37 | 11.4 | 9.90 | 101.0 | 140.8 |
| TwinLiteNet+ Nano | 30,055 | 0.35 G | 17.68 | 56.6 | 4.84 | 206.7 | 175.6 |
| TwinLiteNet+ Small | 119,410 | 1.27 G | 32.81 | 30.5 | 6.41 | 155.9 | 133.7 |
| TwinLiteNet+ Medium | 474,655 | 4.39 G | 65.52 | 15.3 | 10.20 | 98.0 | 113.0 |
| TwinLiteNet+ Large | 1,935,532 | 17.10 G | 207.15 | 4.8 | 23.48 | 42.6 | 60.6 |

The benchmark used a 6-thread CPU and an NVIDIA GeForce RTX 3050 Laptop GPU. Timing varies by hardware, framework version, precision, and fusion settings. Paper accuracy is not reproduced until real BDD100K evaluation is run.

Generate and refresh comparison outputs with:

```bash
python3 -m evaluation.compare_models
```

This creates `comparison.md`, `comparison.csv`, `pareto.png`, and `cpu_vs_gpu.png` in `results/`.

## Architecture Details

- [TwinLiteNet architecture](docs/twinlitenet_architecture.md)
- [TwinLiteNet+ architecture](docs/twinlitenetplus_architecture.md)
- [Implementation notes](docs/implementation.md)

## References

- Che et al., *TwinLiteNet: An Efficient and Lightweight Model for Driveable Area and Lane Segmentation in Self-Driving Cars*, arXiv:2307.10705.
- Che et al., *TwinLiteNet+: An Enhanced Multi-Task Segmentation Model for Autonomous Driving*, arXiv:2403.16958.
- [BDD100K Dataset](https://www.vis.xyz/bdd100k/)
- Official upstream implementations:
  - https://github.com/chequanghuy/TwinLiteNet
  - https://github.com/chequanghuy/TwinLiteNetPlus

## License

See [LICENSE](LICENSE).
