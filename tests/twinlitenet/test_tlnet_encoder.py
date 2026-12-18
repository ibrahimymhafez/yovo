import torch

from models.twinlitenet.model.encoder import ESPNetCEncoder


def test_encoder_output_is_32_channels_at_one_eighth_resolution():
    enc = ESPNetCEncoder().eval()
    out = enc(torch.randn(2, 3, 360, 640))
    assert out.shape == (2, 32, 45, 80)


def test_encoder_custom_depth_and_channels():
    enc = ESPNetCEncoder(p=1, q=2, out_channels=16).eval()
    assert enc(torch.randn(1, 3, 64, 64)).shape == (1, 16, 8, 8)


def test_encoder_block_counts():
    enc = ESPNetCEncoder(p=2, q=3)
    assert len(enc.level2) == 2 and len(enc.level3) == 3


def test_encoder_backward_reaches_input():
    enc = ESPNetCEncoder()
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    enc(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
