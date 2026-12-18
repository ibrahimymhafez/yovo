"""Dual Attention Module (Fu et al., DANet) = Position + Channel attention, fused by sum."""
import torch
import torch.nn as nn

from .modules import CBR


class PAM(nn.Module):
    """Position Attention Module: every pixel attends to every other pixel (spatial context)."""

    def __init__(self, channels):
        super().__init__()
        reduced = max(channels // 8, 1)
        self.query = nn.Conv2d(channels, reduced, 1)
        self.key = nn.Conv2d(channels, reduced, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))  # learned residual weight, starts at 0

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.query(x).view(b, -1, h * w).permute(0, 2, 1)   # (B, N, C')
        k = self.key(x).view(b, -1, h * w)                       # (B, C', N)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)            # (B, N, N)
        v = self.value(x).view(b, c, h * w)                      # (B, C, N)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return self.gamma * out + x


class CAM(nn.Module):
    """Channel Attention Module: channels attend to each other (inter-channel dependencies)."""

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        flat = x.reshape(b, c, h * w)                             # (B, C, N)
        energy = torch.bmm(flat, flat.permute(0, 2, 1))           # (B, C, C)
        energy = energy.max(dim=-1, keepdim=True)[0].expand_as(energy) - energy
        attn = torch.softmax(energy, dim=-1)
        out = torch.bmm(attn, flat).view(b, c, h, w)
        return self.gamma * out + x


class DualAttention(nn.Module):
    """PAM and CAM in parallel, each followed by a 3x3 CBR, fused by element-wise sum,
    then a 1x1 CBR (the fusion layer of the reference implementation)."""

    def __init__(self, channels=32):
        super().__init__()
        self.pam = PAM(channels)
        self.cam = CAM()
        self.conv_pam = CBR(channels, channels, 3, 1)
        self.conv_cam = CBR(channels, channels, 3, 1)
        self.fuse = CBR(channels, channels, 1, 1)

    def forward(self, x):
        return self.fuse(self.conv_pam(self.pam(x)) + self.conv_cam(self.cam(x)))
