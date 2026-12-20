"""Architecture-wide TwinLiteNet+ validation tests."""

import pytest
import torch

from models.twinlitenet_plus.model import TwinLiteNetPlus


PAPER_PARAM_COUNTS = {
    "nano": 30_000,
    "small": 120_000,
    "medium": 480_000,
    "large": 1_940_000,
}


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_parameter_count_matches_paper_reference(name):
    model = TwinLiteNetPlus(name)
    actual = sum(parameter.numel() for parameter in model.parameters())
    reference = PAPER_PARAM_COUNTS[name]

    assert actual == pytest.approx(reference, rel=0.03)


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
@pytest.mark.parametrize("h,w", [(64, 64), (96, 160), (384, 640)])
def test_synthetic_forward_shapes_and_finiteness(name, h, w):
    model = TwinLiteNetPlus(name).eval()
    with torch.no_grad():
        da, ll = model(torch.randn(2, 3, h, w))

    assert da.shape == (2, 2, h, w)
    assert ll.shape == (2, 2, h, w)
    assert torch.isfinite(da).all()
    assert torch.isfinite(ll).all()


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_inputs_containing_nan_or_inf_are_rejected(name):
    model = TwinLiteNetPlus(name).eval()
    for value in (float("nan"), float("inf")):
        x = torch.full((1, 3, 64, 64), value)
        with torch.no_grad(), pytest.raises(ValueError, match="NaN or Inf"):
            model(x)


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_decoder_parameters_are_disjoint(name):
    model = TwinLiteNetPlus(name)
    da_ids = {id(parameter) for parameter in model.da_decoder.parameters()}
    ll_ids = {id(parameter) for parameter in model.ll_decoder.parameters()}
    assert da_ids.isdisjoint(ll_ids)


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_training_backpropagation_for_all_configs(name):
    torch.manual_seed(0)
    model = TwinLiteNetPlus(name).train()
    da, ll = model(torch.randn(1, 3, 64, 64))
    (da.mean() + ll.mean()).backward()

    missing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all()
    ]
    assert missing == []


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_state_dict_shapes_are_internal_consistency_check(name):
    model = TwinLiteNetPlus(name)
    state = model.state_dict()

    reloaded = TwinLiteNetPlus(name)
    reloaded.load_state_dict(state)

    assert set(reloaded.state_dict()) == set(state)
    for key, tensor in state.items():
        assert reloaded.state_dict()[key].shape == tensor.shape
