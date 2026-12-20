"""Tests for TwinLiteNet+ ESP/DESP building blocks."""

import pytest
import torch

from models.twinlitenet_plus.blocks import (
    AvgDownsampler,
    BatchnormRelu,
    ConvBatchnormRelu,
    DepthwiseESP,
    DepthwiseSeparableConv,
    DilatedConv,
    StrideESP,
)


@pytest.mark.parametrize("dilation", [1, 2, 4, 8, 16])
def test_dilated_conv_preserves_spatial_size(dilation):
    x = torch.randn(2, 4, 32, 48)
    out = DilatedConv(4, 6, dilation=dilation)(x)
    assert out.shape == (2, 6, 32, 48)


def test_conv_block_shapes_and_stride():
    x = torch.randn(2, 3, 32, 48)
    assert ConvBatchnormRelu(3, 16)(x).shape == (2, 16, 32, 48)
    assert ConvBatchnormRelu(3, 16, stride=2)(x).shape == (2, 16, 16, 24)


def test_depthwise_separable_conv_is_depthwise_then_pointwise():
    x = torch.randn(2, 16, 32, 48)
    layer = DepthwiseSeparableConv(16, 64, dilation=4)
    assert layer(x).shape == (2, 64, 32, 48)
    assert layer.depthwise.groups == 16


@pytest.mark.parametrize("n_out", [16, 32, 64, 128, 131])
def test_stride_esp_halves_resolution_and_outputs_exact_channels(n_out):
    x = torch.randn(2, 19, 32, 48)
    out = StrideESP(19, n_out)(x)
    assert out.shape == (2, n_out, 16, 24)


@pytest.mark.parametrize("channels", [16, 32, 64, 128])
def test_desp_preserves_shape_and_supports_residual(channels):
    x = torch.randn(2, channels, 16, 24)
    residual = DepthwiseESP(channels, channels, add=True)
    no_residual = DepthwiseESP(channels, channels, add=False)
    assert residual(x).shape == x.shape
    assert no_residual(x).shape == x.shape
    assert residual.add is True
    assert no_residual.add is False


def test_desp_uses_hierarchical_fusion_and_finite_backprop():
    torch.manual_seed(0)
    x = torch.randn(2, 32, 16, 24, requires_grad=True)
    layer = DepthwiseESP(32, 32)
    out = layer(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_stride_esp_finite_backprop():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32, 48, requires_grad=True)
    out = StrideESP(8, 16)(x)
    assert torch.isfinite(out).all()
    out.mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_average_downsampler():
    x = torch.randn(1, 3, 64, 64)
    assert AvgDownsampler(1)(x).shape == (1, 3, 32, 32)
    assert AvgDownsampler(2)(x).shape == (1, 3, 16, 16)


def test_batchnorm_relu_shape():
    x = torch.randn(2, 16, 8, 8)
    assert BatchnormRelu(16)(x).shape == x.shape
