"""End-to-end architecture tests for TwinLiteNet."""
import pytest
import torch
import torch.nn.functional as F

from models.twinlitenet.model import TwinLiteNet

PAPER_PARAMS = 439_633  # Table IV of the paper (full model before re-parameterization)


@pytest.fixture(scope="module")
def model():
    return TwinLiteNet().eval()


def test_forward_returns_two_full_resolution_maps(model):
    with torch.no_grad():
        da, ll = model(torch.randn(1, 3, 360, 640))
    assert da.shape == (1, 2, 360, 640)
    assert ll.shape == (1, 2, 360, 640)


def test_parameter_count_matches_paper(model):
    assert sum(p.numel() for p in model.parameters()) == PAPER_PARAMS


@pytest.mark.parametrize("h,w", [(64, 64), (96, 160), (128, 224)])
def test_various_input_sizes(model, h, w):
    with torch.no_grad():
        da, ll = model(torch.randn(2, 3, h, w))
    assert da.shape == ll.shape == (2, 2, h, w)


@pytest.mark.parametrize("h,w", [(360, 641), (361, 640), (100, 100)])
def test_rejects_sizes_not_divisible_by_8(model, h, w):
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, h, w))


def test_eval_forward_is_deterministic_and_finite(model):
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    for u, v in zip(a, b):
        assert torch.isfinite(u).all()
        assert torch.equal(u, v)


def test_two_heads_have_independent_weights(model):
    da_ids = {id(p) for p in model.da_decoder.parameters()}
    ll_ids = {id(p) for p in model.ll_decoder.parameters()}
    assert da_ids.isdisjoint(ll_ids)


def test_heads_share_one_encoder_but_differ_in_output():
    torch.manual_seed(0)
    m = TwinLiteNet().eval()
    with torch.no_grad():
        da, ll = m(torch.randn(1, 3, 64, 64))
    assert not torch.allclose(da, ll)


def test_every_parameter_receives_a_gradient():
    m = TwinLiteNet().train()
    # gamma is 0 at init, which blocks gradient into PAM/CAM internals; make it non-zero
    m.attention.pam.gamma.data.fill_(0.5)
    m.attention.cam.gamma.data.fill_(0.5)
    da, ll = m(torch.randn(2, 3, 64, 96))
    (da.mean() + ll.mean()).backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert missing == []


def test_can_overfit_a_tiny_batch():
    """Smoke test: a few Adam steps on one batch must reduce the loss."""
    torch.manual_seed(0)
    m = TwinLiteNet().train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 64, 96)
    t_da = torch.randint(0, 2, (2, 64, 96))
    t_ll = torch.randint(0, 2, (2, 64, 96))

    def step():
        opt.zero_grad()
        da, ll = m(x)
        loss = F.cross_entropy(da, t_da) + F.cross_entropy(ll, t_ll)
        loss.backward()
        opt.step()
        return loss.item()

    first = step()
    for _ in range(15):
        last = step()
    assert last < first


def test_custom_depth_config():
    m = TwinLiteNet(p=1, q=1).eval()
    with torch.no_grad():
        da, _ = m(torch.randn(1, 3, 64, 64))
    assert da.shape == (1, 2, 64, 64)
    assert sum(p.numel() for p in m.parameters()) < PAPER_PARAMS
