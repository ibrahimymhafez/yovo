"""ESPNet-C encoder used as the shared backbone of TwinLiteNet."""
import torch
import torch.nn as nn

from .modules import CBR, DilatedParllelResidualBlockB, DownSamplerB, InputProjectionA


class ESPNetCEncoder(nn.Module):
    """Efficient Spatial Pyramid encoder (ESPNet-C) with image re-injection.

    Resolution: H x W -> H/2 -> H/4 -> H/8.
    The raw image (average-pooled) is concatenated back at the H/2 and H/4 stages
    to recover spatial detail lost by down-sampling. A final 3x3 CBR compresses the
    concatenated 256 channels to the compact feature map A of the paper
    (32 x H/8 x W/8).

    Args:
        p: number of ESP blocks at the H/4 stage (TwinLiteNet uses 2).
        q: number of ESP blocks at the H/8 stage (TwinLiteNet uses 3).
        out_channels: channels of the returned feature map (paper: 32).
    """

    def __init__(self, p=2, q=3, out_channels=32, in_channels=3):
        super().__init__()
        c1, c2 = 16 + in_channels, 128 + in_channels
        self.level1 = CBR(in_channels, 16, 3, 2)
        self.sample1 = InputProjectionA(1)
        self.sample2 = InputProjectionA(2)
        self.b1 = CBR(c1, c1, 3)

        self.level2_0 = DownSamplerB(c1, 64)
        self.level2 = nn.ModuleList([DilatedParllelResidualBlockB(64, 64) for _ in range(p)])
        self.b2 = CBR(c2, c2, 3)

        self.level3_0 = DownSamplerB(c2, 128)
        self.level3 = nn.ModuleList([DilatedParllelResidualBlockB(128, 128) for _ in range(q)])
        self.b3 = CBR(256, out_channels, 3)
        self.out_channels = out_channels

    def forward(self, x):
        out0 = self.level1(x)                                    # H/2
        inp1 = self.sample1(x)                                   # H/2
        inp2 = self.sample2(x)                                   # H/4
        out0_cat = self.b1(torch.cat([out0, inp1], 1))

        out1_0 = self.level2_0(out0_cat)                         # H/4
        out1 = out1_0
        for layer in self.level2:
            out1 = layer(out1)
        out1_cat = self.b2(torch.cat([out1, out1_0, inp2], 1))

        out2_0 = self.level3_0(out1_cat)                         # H/8
        out2 = out2_0
        for layer in self.level3:
            out2 = layer(out2)
        return self.b3(torch.cat([out2_0, out2], 1))             # (B, 32, H/8, W/8)
