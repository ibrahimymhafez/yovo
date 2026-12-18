"""Task-specific decoder branch (one per task: drivable area, lane line)."""
import torch.nn as nn

from .modules import BN_EPS


class UPx2(nn.Module):
    """x2 up-sampling block: ConvTranspose2d -> BatchNorm -> PReLU (paper Fig. 2)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(n_in, n_out, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        return self.act(self.bn(self.deconv(x)))


class SegDecoder(nn.Module):
    """Three chained UPx2 blocks: 32 x H/8 -> 16 x H/4 -> 8 x H/2 -> 2 x H (paper Fig. 2).

    Like the authors' reference code, the last block is also a UPx2 (BN + PReLU),
    producing the 2-channel (background / foreground) map.
    """

    def __init__(self, in_channels=32, num_classes=2):
        super().__init__()
        self.up1 = UPx2(in_channels, in_channels // 2)
        self.up2 = UPx2(in_channels // 2, in_channels // 4)
        self.out = UPx2(in_channels // 4, num_classes)

    def forward(self, x):
        return self.out(self.up2(self.up1(x)))
