"""TwinLiteNet+ end-to-end architecture."""

import torch
import torch.nn as nn

from .attention import PCAA
from .blocks import ConvBatchnormRelu
from .config import TwinLiteNetPlusConfig, get_config
from .decoder import TwinLiteNetPlusDecoder
from .encoder import Encoder


class TwinLiteNetPlus(nn.Module):
    """Shared TwinLiteNet+ encoder and PCAA with two independent decoders.

    Returns:
        (drivable_area, lane_line), each with shape (B, 2, H, W).
    """

    def __init__(self, config=None):
        super().__init__()
        if isinstance(config, TwinLiteNetPlusConfig):
            model_config = config
        elif isinstance(config, str):
            model_config = get_config(config)
        elif config is None:
            model_config = get_config("nano")
        else:
            raise TypeError("config must be a TwinLiteNet+ name or TwinLiteNetPlusConfig")

        self.config = model_config
        self.encoder = Encoder(model_config)
        self.pcaa = PCAA(
            feat_in=model_config.pcaa,
            num_classes=model_config.pcaa,
            bin_size=(2, 4),
        )
        self.conv_pcaa = ConvBatchnormRelu(
            model_config.pcaa,
            model_config.post_pcaa_conv,
            k_size=3,
        )
        self.da_decoder = TwinLiteNetPlusDecoder(model_config)
        self.ll_decoder = TwinLiteNetPlusDecoder(model_config)

    def forward(self, x):
        h, w = x.shape[-2:]
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf values")
        if h % 8 or w % 8:
            raise ValueError(
                f"Input H and W must be divisible by 8, got {h}x{w}"
            )

        feature, inp1, inp2 = self.encoder(x)
        feature = self.conv_pcaa(self.pcaa(feature))

        drivable_area = self.da_decoder(feature, inp1, inp2)
        lane_line = self.ll_decoder(feature, inp1, inp2)
        return drivable_area, lane_line
