# TwinLiteNet architecture

Implementation of the model from *TwinLiteNet: An Efficient and Lightweight Model for
Driveable Area and Lane Segmentation in Self-Driving Cars* (arXiv 2307.10705).
Code: `models/twinlitenet/model/`. Tests: `tests/twinlitenet/`.

## Data flow (input 3 x 360 x 640)

| Stage | Module | Output |
|-------|--------|--------|
| Encoder | `ESPNetCEncoder` (ESPNet-C, p=2, q=3) | 32 x 45 x 80 (H/8, W/8) |
| Attention | `DualAttention` (PAM + CAM, sum fusion, 1x1 CBR) | 32 x 45 x 80 |
| Decoder (x2) | `SegDecoder` = 3 x `UPx2` (32 -> 16 -> 8 -> 2) | 2 x 360 x 640 |

`TwinLiteNet.forward(x)` returns a tuple `(drivable_area, lane_line)`; each is a `(B, 2, H, W)`
tensor (channel 0 = background, channel 1 = foreground). The last decoder block includes
BatchNorm + PReLU as in the authors' code, so outputs are fed straight to the loss
(Focal + Tversky, implemented by the training members).

## Usage

```python
import torch
from models.twinlitenet.model import TwinLiteNet

model = TwinLiteNet().eval()
da, ll = model(torch.randn(1, 3, 360, 640))
```

Input height and width must be divisible by 8 (otherwise `ValueError`).

## Validation

- Parameter count is 439,633, exactly the full-model figure in Table IV of the paper.
- With identical weights (and non-zero PAM/CAM gammas), outputs match the authors' public
  implementation (github.com/chequanghuy/TwinLiteNet, `model/TwinLite.py`) bit for bit.
- `python3 -m pytest` runs the unit and end-to-end architecture tests.

## Notes for the training members

- PAM builds an N x N attention matrix with N = (H/8) * (W/8) = 3600 at 360 x 640, about 52 MB
  per image in the forward pass, so a batch of 32 needs a large GPU. Lower the batch size if you
  hit out-of-memory errors.
- The paper's re-parameterization (fusing Conv + BN for inference) is not part of this
  architecture module; it belongs to the evaluation/inference side.
