import torch

from models.twinlitenet.model.attention import CAM, PAM, DualAttention


def test_pam_and_cam_preserve_shape():
    x = torch.randn(2, 32, 9, 16)
    assert PAM(32)(x).shape == x.shape
    assert CAM()(x).shape == x.shape


def test_pam_and_cam_are_identity_at_init():
    # gamma starts at 0, so PAM/CAM must initially return the input unchanged
    x = torch.randn(2, 32, 9, 16)
    assert torch.allclose(PAM(32)(x), x)
    assert torch.allclose(CAM()(x), x)


def test_attention_changes_output_once_gamma_is_nonzero():
    x = torch.randn(1, 32, 8, 8)
    pam, cam = PAM(32), CAM()
    pam.gamma.data.fill_(1.0)
    cam.gamma.data.fill_(1.0)
    assert not torch.allclose(pam(x), x)
    assert not torch.allclose(cam(x), x)


def test_gamma_is_learnable_and_gets_gradient():
    pam = PAM(32)
    pam.gamma.data.fill_(0.5)
    pam(torch.randn(1, 32, 8, 8)).sum().backward()
    assert pam.gamma.requires_grad and pam.gamma.grad is not None


def test_dual_attention_shape_and_grad():
    m = DualAttention(32)
    x = torch.randn(2, 32, 9, 16, requires_grad=True)
    out = m(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
