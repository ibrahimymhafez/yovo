import torch

from models.twinlitenet.model.decoder import SegDecoder, UPx2


def test_upx2_doubles_resolution():
    assert UPx2(32, 16)(torch.randn(1, 32, 5, 7)).shape == (1, 16, 10, 14)


def test_decoder_restores_full_resolution_with_two_classes():
    out = SegDecoder()(torch.randn(2, 32, 45, 80))
    assert out.shape == (2, 2, 360, 640)


def test_decoder_intermediate_channels_match_paper_fig2():
    dec = SegDecoder()
    x = torch.randn(1, 32, 8, 8)
    h1 = dec.up1(x)
    h2 = dec.up2(h1)
    assert h1.shape == (1, 16, 16, 16) and h2.shape == (1, 8, 32, 32)
