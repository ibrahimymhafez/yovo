import pytest
import torch

from models.twinlitenet.model.modules import (
    BR, CBR, C, CDilated, DilatedParllelResidualBlockB, DownSamplerB, InputProjectionA,
)


def test_cbr_shape_and_stride():
    x = torch.randn(2, 3, 32, 48)
    assert CBR(3, 16, 3, 1)(x).shape == (2, 16, 32, 48)
    assert CBR(3, 16, 3, 2)(x).shape == (2, 16, 16, 24)


def test_br_and_c_keep_shape():
    x = torch.randn(2, 8, 10, 10)
    assert BR(8)(x).shape == x.shape
    assert C(8, 4, 1)(x).shape == (2, 4, 10, 10)


@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_dilated_conv_keeps_spatial_size(d):
    x = torch.randn(1, 4, 24, 24)
    assert CDilated(4, 6, 3, 1, d)(x).shape == (1, 6, 24, 24)


@pytest.mark.parametrize("n_out", [64, 128, 131])  # 131 checks the remainder logic
def test_downsampler_halves_resolution_and_outputs_n_out(n_out):
    x = torch.randn(2, 19, 32, 48)
    assert DownSamplerB(19, n_out)(x).shape == (2, n_out, 16, 24)


def test_residual_block_shape_and_residual_flag():
    x = torch.randn(2, 64, 16, 16)
    assert DilatedParllelResidualBlockB(64, 64)(x).shape == x.shape
    assert DilatedParllelResidualBlockB(64, 64, add=True).add is True
    assert DilatedParllelResidualBlockB(64, 64, add=False).add is False


def test_input_projection_downsamples():
    x = torch.randn(1, 3, 64, 64)
    assert InputProjectionA(1)(x).shape == (1, 3, 32, 32)
    assert InputProjectionA(2)(x).shape == (1, 3, 16, 16)
