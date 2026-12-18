"""TwinLiteNet: one shared encoder + dual attention, two decoders (drivable area, lane line)."""
import torch.nn as nn

from .attention import DualAttention
from .decoder import SegDecoder
from .encoder import ESPNetCEncoder


class TwinLiteNet(nn.Module):
    """Input : (B, 3, H, W) with H and W divisible by 8 (the paper trains at 360 x 640).
    Output: tuple (drivable_area, lane_line); each is (B, 2, H, W),
            channel 0 = background, channel 1 = foreground.
    """

    STRIDE = 8

    def __init__(self, p=2, q=3, feat_channels=32, num_classes=2, in_channels=3):
        super().__init__()
        self.encoder = ESPNetCEncoder(p, q, feat_channels, in_channels)
        self.attention = DualAttention(feat_channels)
        self.da_decoder = SegDecoder(feat_channels, num_classes)  # drivable area head
        self.ll_decoder = SegDecoder(feat_channels, num_classes)  # lane line head

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % self.STRIDE or w % self.STRIDE:
            raise ValueError(f"Input H and W must be divisible by {self.STRIDE}, got {h}x{w}")
        feat = self.attention(self.encoder(x))
        return self.da_decoder(feat), self.ll_decoder(feat)
