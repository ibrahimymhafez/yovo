"""Tests for TwinLiteNet+ UCB and USB decoder blocks."""

import pytest
import torch

from models.twinlitenet_plus.config import TWINLITENET_PLUS_CONFIGS
from models.twinlitenet_plus.decoder import TwinLiteNetPlusDecoder, UCB, USB


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_decoder_full_resolution_progression(name):
    config = TWINLITENET_PLUS_CONFIGS[name]
    decoder = TwinLiteNetPlusDecoder(config).eval()

    feature = torch.randn(2, config.post_pcaa_conv, 48, 80)
    inp1 = torch.randn(2, 3, 192, 320)
    inp2 = torch.randn(2, 3, 96, 160)

    out = decoder(feature, inp1, inp2)
    assert out.shape == (2, 2, 384, 640)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_decoder_named_channel_progression(name):
    config = TWINLITENET_PLUS_CONFIGS[name]
    decoder = TwinLiteNetPlusDecoder(config)

    assert decoder.ucb1.up.in_channels == config.post_pcaa_conv
    assert decoder.ucb1.up.out_channels == config.first_ucb
    assert decoder.ucb2.up.in_channels == config.first_ucb
    assert decoder.ucb2.up.out_channels == config.second_ucb
    assert decoder.usb.deconv.in_channels == config.second_ucb
    assert decoder.usb.deconv.out_channels == config.usb_output


def test_ucb_halves_no_resolution_is_correct():
    ucb = UCB(8, 4, shortcut_channels=3).eval()
    x = torch.randn(2, 8, 24, 40)
    shortcut = torch.randn(2, 3, 48, 80)
    out = ucb(x, shortcut)
    assert out.shape == (2, 4, 48, 80)


def test_ucb_rejects_wrong_shortcut_resolution():
    ucb = UCB(8, 4)
    with pytest.raises(ValueError, match="shortcut resolution"):
        ucb(torch.randn(1, 8, 24, 40), torch.randn(1, 3, 96, 160))


def test_usb_doubles_and_outputs_two_classes():
    usb = USB(8, 2).eval()
    out = usb(torch.randn(2, 8, 48, 80))
    assert out.shape == (2, 2, 96, 160)


def test_decoder_rejects_wrong_shortcuts():
    decoder = TwinLiteNetPlusDecoder("nano")
    feature = torch.randn(1, 8, 48, 80)

    with pytest.raises(ValueError, match="inp2 must"):
        decoder(feature, torch.randn(1, 3, 192, 320), torch.randn(1, 3, 48, 80))

    with pytest.raises(ValueError, match="inp1 must"):
        decoder(feature, torch.randn(1, 3, 96, 160), torch.randn(1, 3, 96, 160))


def test_da_and_lane_decoders_have_independent_parameters():
    da = TwinLiteNetPlusDecoder("medium")
    ll = TwinLiteNetPlusDecoder("medium")
    da_ids = {id(parameter) for parameter in da.parameters()}
    ll_ids = {id(parameter) for parameter in ll.parameters()}
    assert da_ids.isdisjoint(ll_ids)


def test_decoder_finite_backpropagation():
    torch.manual_seed(0)
    decoder = TwinLiteNetPlusDecoder("nano").train()
    feature = torch.randn(2, 8, 48, 80, requires_grad=True)
    inp1 = torch.randn(2, 3, 192, 320, requires_grad=True)
    inp2 = torch.randn(2, 3, 96, 160, requires_grad=True)

    out = decoder(feature, inp1, inp2)
    out.mean().backward()

    for tensor in (feature, inp1, inp2):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()

    missing = [
        name
        for name, parameter in decoder.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all()
    ]
    assert missing == []
