"""Tests for TwinLiteNet+ PCAA attention."""

import pytest
import torch

from models.twinlitenet_plus.attention import GCN, PCAA, patch_recover, patch_split


@pytest.mark.parametrize("h,w", [(48, 80), (8, 12), (16, 24)])
def test_patch_split_recover_round_trip(h, w):
    x = torch.randn(2, 16, h, w)
    patches = patch_split(x, (2, 4))
    assert patches.shape == (2, 8, h // 2, w // 4, 16)
    recovered = patch_recover(patches, (2, 4))
    assert torch.equal(recovered, x)


def test_patch_split_rejects_incompatible_feature_map():
    with pytest.raises(ValueError, match="must be divisible"):
        patch_split(torch.randn(1, 16, 7, 20), (2, 4))


@pytest.mark.parametrize("channels", [16, 32, 64, 128])
def test_pcaa_preserves_four_config_shapes(channels):
    x = torch.randn(2, channels, 48, 80)
    out = PCAA(channels)(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_pcaa_rejects_wrong_input_channels():
    with pytest.raises(ValueError, match="expected 16 channels"):
        PCAA(16)(torch.randn(1, 32, 48, 80))


@pytest.mark.parametrize("h,w", [(9, 9), (5, 5), (3, 7)])
def test_pcaa_pads_and_crops_patch_incompatible_size(h, w):
    x = torch.randn(1, 16, h, w, requires_grad=True)
    out = PCAA(16)(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_gcn_preserves_local_feature_shape():
    x = torch.randn(2, 8, 16, 32)
    out = GCN(8, 32)(x)
    assert out.shape == x.shape


def test_pcaa_backpropagation_is_finite():
    torch.manual_seed(0)
    module = PCAA(16)
    x = torch.randn(2, 16, 48, 80, requires_grad=True)
    out = module(x)
    out.mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    missing = [
        name
        for name, parameter in module.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all()
    ]
    assert missing == []


def test_pcaa_residual_changes_feature_representations():
    torch.manual_seed(0)
    x = torch.randn(1, 16, 48, 80)
    out = PCAA(16).eval()(x)
    assert out.shape == x.shape
    assert not torch.equal(out, x)
