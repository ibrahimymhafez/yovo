"""End-to-end integration tests for TwinLiteNet+."""

import pytest
import torch

from models.twinlitenet_plus.model import TwinLiteNetPlus


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_all_configs_return_two_full_resolution_maps(name):
    model = TwinLiteNetPlus(name).eval()
    da, ll = model(torch.randn(1, 3, 64, 96))
    assert da.shape == (1, 2, 64, 96)
    assert ll.shape == (1, 2, 64, 96)
    assert torch.isfinite(da).all()
    assert torch.isfinite(ll).all()


def test_paper_input_resolution():
    da, ll = TwinLiteNetPlus("nano").eval()(torch.randn(1, 3, 384, 640))
    assert da.shape == (1, 2, 384, 640)
    assert ll.shape == (1, 2, 384, 640)


@pytest.mark.parametrize("h,w", [(72, 72), (40, 40), (24, 56)])
def test_model_supports_other_sizes_divisible_by_eight(h, w):
    model = TwinLiteNetPlus("nano").eval()
    da, ll = model(torch.randn(1, 3, h, w))
    assert da.shape == (1, 2, h, w)
    assert ll.shape == (1, 2, h, w)


@pytest.mark.parametrize("h,w", [(63, 64), (64, 65), (100, 100)])
def test_model_rejects_sizes_not_divisible_by_eight(h, w):
    with pytest.raises(ValueError, match="divisible by 8"):
        TwinLiteNetPlus("nano")(torch.randn(1, 3, h, w))


def test_da_and_ll_decoders_are_independent():
    model = TwinLiteNetPlus("nano")
    da_ids = {id(parameter) for parameter in model.da_decoder.parameters()}
    ll_ids = {id(parameter) for parameter in model.ll_decoder.parameters()}
    assert da_ids.isdisjoint(ll_ids)


def test_shared_encoder_is_not_replaced_by_two_encoders():
    model = TwinLiteNetPlus("small")
    assert hasattr(model, "encoder")
    assert sum(1 for _ in model.encoder.parameters()) > 0


def test_deterministic_eval_forward():
    model = TwinLiteNetPlus("nano").eval()
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        first = model(x)
        second = model(x)
    for first_map, second_map in zip(first, second):
        assert torch.equal(first_map, second_map)


def test_end_to_end_backpropagation_is_finite():
    torch.manual_seed(0)
    model = TwinLiteNetPlus("nano").train()
    da, ll = model(torch.randn(2, 3, 64, 96, requires_grad=True))
    (da.mean() + ll.mean()).backward()

    missing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all()
    ]
    assert missing == []


def test_decoder_outputs_are_not_shared_instances():
    model = TwinLiteNetPlus("nano")
    assert model.da_decoder is not model.ll_decoder
