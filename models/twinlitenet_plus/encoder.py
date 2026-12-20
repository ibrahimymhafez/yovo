"""TwinLiteNet+ shared encoder."""

import torch
import torch.nn as nn

from .blocks import (
    AvgDownsampler,
    ConvBatchnormRelu,
    DepthwiseESP,
    StrideESP,
)
from .config import TwinLiteNetPlusConfig, get_config


class Encoder(nn.Module):
    """ESPNet-C style TwinLiteNet+ encoder with RGB image shortcuts.

    Returns:
        feature: encoder representation at H/8 x W/8, channels final_encoder_conv.
        inp1: RGB image downsampled to H/2 x W/2 for the first decoder UCB.
        inp2: RGB image downsampled to H/4 x W/4 for the second encoder stage
              and the first decoder UCB.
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

        self.level1 = ConvBatchnormRelu(
            model_config.input_channels,
            model_config.initial_conv,
            k_size=3,
            stride=2,
        )
        self.sample1 = AvgDownsampler(1)
        self.sample2 = AvgDownsampler(2)

        self.b1 = ConvBatchnormRelu(
            model_config.initial_conv + model_config.input_channels,
            model_config.second_conv,
        )
        self.level2_0 = StrideESP(
            model_config.second_conv,
            model_config.first_stride_esp,
        )
        self.level2 = nn.ModuleList(
            [
                DepthwiseESP(model_config.p_desp, model_config.p_desp)
                for _ in range(model_config.p)
            ]
        )

        b2_in = model_config.p_desp + model_config.first_stride_esp + model_config.input_channels
        self.b2 = ConvBatchnormRelu(b2_in, model_config.intermediate_conv)

        level3_in = model_config.intermediate_conv
        self.level3_0 = StrideESP(
            level3_in,
            model_config.second_stride_esp,
        )
        self.level3 = nn.ModuleList(
            [
                DepthwiseESP(model_config.q_desp, model_config.q_desp)
                for _ in range(model_config.q)
            ]
        )

        b3_in = model_config.second_stride_esp + model_config.q_desp
        self.b3 = ConvBatchnormRelu(b3_in, model_config.final_encoder_conv)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            raise ValueError(
                f"Input H and W must be divisible by 8, got {h}x{w}"
            )

        out0 = self.level1(x)
        inp1 = self.sample1(x)
        inp2 = self.sample2(x)

        out0_cat = self.b1(torch.cat([out0, inp1], dim=1))
        out1_0 = self.level2_0(out0_cat)
        out1 = out1_0
        for layer in self.level2:
            out1 = layer(out1)

        out1_cat = self.b2(torch.cat([out1, out1_0, inp2], dim=1))
        out2_0 = self.level3_0(out1_cat)

        out2 = out2_0
        for layer in self.level3:
            out2 = layer(out2)

        feature = self.b3(torch.cat([out2_0, out2], dim=1))
        return feature, inp1, inp2
