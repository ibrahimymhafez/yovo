"""Tests for the TwinLiteNet+ shared encoder."""

import pytest
import torch

from models.twinlitenet_plus.config import TWINLITENET_PLUS_CONFIGS
from models.twinlitenet_plus.encoder import Encoder


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_encoder_returns_feature_and_both_image_shortcuts(name):
    config = TWINLITENET_PLUS_CONFIGS[name]
    encoder = Encoder(config).eval()

    feature, inp1, inp2 = encoder(torch.randn(2, 3, 64, 96))

    assert feature.shape == (2, config.final_encoder_conv, 8, 12)
    assert inp1.shape == (2, 3, 32, 48)
    assert inp2.shape == (2, 3, 16, 24)
    assert torch.isfinite(feature).all()


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_p_and_q_repetition_counts(name):
    config = TWINLITENET_PLUS_CONFIGS[name]
    encoder = Encoder(config)
    assert len(encoder.level2) == config.p
    assert len(encoder.level3) == config.q


@pytest.mark.parametrize("h,w", [(64, 96), (384, 640)])
def test_640x384_and_divisible_sizes(h, w):
    encoder = Encoder("nano").eval()
    feature, inp1, inp2 = encoder(torch.randn(1, 3, h, w))
    assert feature.shape == (1, 16, h // 8, w // 8)
    assert inp1.shape == (1, 3, h // 2, w // 2)
    assert inp2.shape == (1, 3, h // 4, w // 4)


@pytest.mark.parametrize("h,w", [(63, 64), (64, 65), (100, 100)])
def test_encoder_rejects_sizes_not_divisible_by_eight(h, w):
    with pytest.raises(ValueError, match="divisible by 8"):
        Encoder("nano")(torch.randn(1, 3, h, w))


def test_encoder_named_channels_are_exact():
    config = TWINLITENET_PLUS_CONFIGS["nano"]
    encoder = Encoder(config)
    assert encoder.level1.conv.out_channels == config.initial_conv
    assert encoder.b1.conv.out_channels == config.second_conv
    assert encoder.level2_0.bn.num_features == config.first_stride_esp
    assert encoder.b2.conv.out_channels == config.intermediate_conv
    assert encoder.level3_0.bn.num_features == config.second_stride_esp
    assert encoder.b3.conv.out_channels == config.final_encoder_conv


def test_encoder_finite_backpropagation():
    torch.manual_seed(0)
    encoder = Encoder("nano").train()
    feature, inp1, inp2 = encoder(torch.randn(2, 3, 64, 96, requires_grad=True))
    (feature.mean() + inp1.mean() + inp2.mean()).backward()

    missing = [
        name
        for name, parameter in encoder.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all()
    ]
    assert missing == []
