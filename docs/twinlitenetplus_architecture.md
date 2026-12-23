# TwinLiteNet+ Architecture

This document describes the TwinLiteNet+ architecture implemented in `models/twinlitenet_plus/`. The model uses a shared encoder and PCAA feature refinement module followed by independent drivable-area and lane decoders.

## Model Interface

```python
import torch
from models.twinlitenet_plus import TwinLiteNetPlus

model = TwinLiteNetPlus(config="medium").eval()
image = torch.randn(1, 3, 384, 640)
drivable_area, lane_line = model(image)

assert drivable_area.shape == (1, 2, 384, 640)
assert lane_line.shape == (1, 2, 384, 640)
```

Supported configurations are `nano`, `small`, `medium`, and `large`; omitting `config` selects Nano. Inputs use NCHW layout with three RGB channels, and height and width must be divisible by 8. NaN or Inf inputs raise `ValueError`. Outputs are two-channel full-resolution score maps; the model does not apply softmax.

The returned tuple is `(drivable_area, lane_line)`, matching the official repository's forward method and its training/inference callers. Algorithm 1 in the paper prints the return order as lane first and drivable area second; this implementation follows the executable official-code order.

## Architecture Flow

For input `(B, 3, H, W)`, the encoder returns the H/8 feature tensor, an H/2 RGB shortcut `I1`, and an H/4 RGB shortcut `I2`. PCAA refines the encoder feature, followed by a 3x3 Conv-BN-PReLU projection. Two independent decoder branches restore the original resolution.

| Stage | Operation | Shape for a 640x384 input |
|---|---|---|
| Input | RGB image | `(B, 3, 384, 640)` |
| Initial | stride-2 Conv-BN-PReLU | `(B, C0, 192, 320)` |
| Shortcut `I1` | one 3x3 average-pooling step | `(B, 3, 192, 320)` |
| Shortcut `I2` | two 3x3 average-pooling steps | `(B, 3, 96, 160)` |
| Encoder fusion 1 | concatenate initial feature and `I1`, then Conv-BN-PReLU | `(B, C1, 192, 320)` |
| Encoder stage 1 | Stride ESP, then P DESP blocks | `(B, C2, 96, 160)` |
| Encoder fusion 2 | concatenate DESP output, Stride ESP output, and `I2`, then Conv-BN-PReLU | `(B, C3, 96, 160)` |
| Encoder stage 2 | Stride ESP, then Q DESP blocks | `(B, C4, 48, 80)` |
| Encoder output | concatenate second Stride ESP and Q-DESP features, then Conv-BN-PReLU | `(B, C5, 48, 80)` |
| Attention and projection | PCAA, then Conv-BN-PReLU | `(B, Cpost, 48, 80)` |
| Decoder UCB 1 | upsample to H/4, concatenate `I2`, two convolutions | `(B, U1, 96, 160)` |
| Decoder UCB 2 | upsample to H/2, concatenate `I1`, two convolutions | `(B, U2, 192, 320)` |
| Decoder USB | upsample to H, final convolution | `(B, 2, 384, 640)` |

`I1` and `I2` are average-pooled image shortcuts returned by the encoder. Input dimensions divisible by 8 align encoder and decoder resolutions. PCAA operates on a 2x4 patch grid; if an H/8 feature dimension is not divisible by that grid, it replicate-pads the feature map for attention and crops the refined output to the original dimensions.

## ESP and DESP

Stride ESP and DESP use Reduce, Split, Transform, and Merge stages. Their five transform branches use dilation rates 1, 2, 4, 8, and 16, with hierarchical feature fusion accumulating the rates 2 through 16 before concatenation. Stride ESP uses standard dilated convolutions and downsamples by two. DESP uses depthwise dilated separable convolutions, preserves spatial size, and adds an identity residual when its input and output channel counts match. BatchNorm and PReLU follow the merged output.

## PCAA

PCAA follows the official TwinLiteNet+ CAAM/PCAA operations. A 1x1 convolution predicts partial class activation maps. Pooled sigmoid class scores weight local class representations within each 2x4 patch grid. A graph convolution refines these representations; patch-level features are fused, and learned query/key/value projections compute pixel-to-class affinity. The result is projected, normalized, activated, cropped if padding was needed, and added to the residual input. PCAA preserves the feature channel count and original spatial dimensions.

## Decoder

Each task has its own `UCB -> UCB -> USB` branch and independent learnable parameters. A UCB uses a 2x transposed convolution, BatchNorm and PReLU, concatenates the matching downsampled RGB shortcut, then applies two Conv-BN-PReLU layers. USB uses a 2x transposed convolution followed by BatchNorm, PReLU, and a 3x3 Conv-BN-PReLU; it has no image shortcut.

## Configurations

Channel values follow Table 1 of the paper. `C2` is both the first Stride ESP output and the P-DESP width; `C4` is both the second Stride ESP output and the Q-DESP width.

| Stage | Nano | Small | Medium | Large |
|---|---:|---:|---:|---:|
| P / Q | 1 / 1 | 2 / 3 | 3 / 5 | 5 / 7 |
| Initial Conv (`C0`) | 4 | 8 | 16 | 32 |
| Second Conv (`C1`) | 8 | 16 | 32 | 64 |
| First Stride ESP / P DESP (`C2`) | 16 | 32 | 64 | 128 |
| Intermediate Conv (`C3`) | 32 | 64 | 128 | 256 |
| Second Stride ESP / Q DESP (`C4`) | 32 | 64 | 128 | 256 |
| Final encoder Conv / PCAA (`C5`) | 16 | 32 | 64 | 128 |
| Post-PCAA Conv (`Cpost`) | 8 | 16 | 32 | 64 |
| First UCB (`U1`) | 4 | 8 | 16 | 32 |
| Second UCB (`U2`) | 4 | 8 | 8 | 8 |
| USB output | 2 | 2 | 2 | 2 |
| Parameters (measured) | 30,055 | 119,410 | 474,655 | 1,935,532 |
| Parameters (paper, approximate) | 0.03M | 0.12M | 0.48M | 1.94M |
| FLOPs (paper reference) | 0.57G | 1.40G | 4.63G | 17.58G |

Measured parameter counts are from this PyTorch implementation. Paper FLOP values are references, not measurements from this repository's current test suite.

## Verification

Run the architecture tests from the repository root:

```bash
python3 -m pytest -q tests/twinlitenet_plus
```

Tests cover all four configurations, individual blocks, encoder and shortcut shapes, PCAA patch operations, decoder resolution and parameter independence, end-to-end forward/backward behavior, finite values, and approximate parameter counts. State-dictionary reload is checked internally for shape consistency. Numerical output equivalence against official pretrained weights has not been established.

## Reproduction Notes

- Table 1 specifies 4 channels for Nano's second UCB. The official repository hardcodes this stage to 8 channels for all configurations. This package follows Table 1 for Nano, so its Nano state-dictionary shape differs from the official code at that decoder stage.
- Algorithm 1 lists lane output before drivable-area output. The official implementation and its callers return drivable area first; this package follows the code order.
- The official repository names the attention class `CAAM`, while the paper calls the mechanism PCAA. This package exposes it as `PCAA` and follows the official module operations.
- This package implements the architecture only. Dataset handling, training, losses, and deployment logic remain outside this architecture module.

## References and Attribution

- Che et al., *TwinLiteNet+: An Enhanced Multi-Task Segmentation Model for Autonomous Driving*, arXiv:2403.16958v5, https://arxiv.org/abs/2403.16958.
- Official TwinLiteNet+ implementation: https://github.com/chequanghuy/TwinLiteNetPlus.
- The upstream repository identifies its code license as MIT. The paper PDF metadata identifies CC BY-NC-SA 4.0. These are separate works and license notices; review the upstream license and paper terms when redistributing source or derived materials.