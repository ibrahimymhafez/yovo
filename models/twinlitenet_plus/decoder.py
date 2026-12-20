"""TwinLiteNet+ UCB and USB decoder blocks."""

import torch
import torch.nn as nn

from .blocks import ConvBatchnormRelu
from .config import TwinLiteNetPlusConfig, get_config


BN_EPS = 1e-3


class USB(nn.Module):
    """Upper Simple Block: transposed convolution, convolution, BN, PReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            padding=0,
            output_padding=0,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=BN_EPS)
        self.act = nn.PReLU(out_channels)
        self.conv = ConvBatchnormRelu(out_channels, out_channels, k_size=3)

    def forward(self, x):
        x = self.deconv(x)
        x = self.act(self.bn(x))
        return self.conv(x)


class UCB(nn.Module):
    """Upper Convolution Block with an RGB shortcut concatenation."""

    def __init__(self, in_channels, out_channels, shortcut_channels=3):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            padding=0,
            output_padding=0,
            bias=False,
        )
        self.up_bn = nn.BatchNorm2d(out_channels, eps=BN_EPS)
        self.up_act = nn.PReLU(out_channels)
        self.conv1 = ConvBatchnormRelu(
            out_channels + shortcut_channels,
            out_channels,
            k_size=3,
        )
        self.conv2 = ConvBatchnormRelu(out_channels, out_channels, k_size=3)

    def forward(self, x, shortcut):
        x = self.up(x)
        x = self.up_act(self.up_bn(x))
        if x.shape[-2:] != shortcut.shape[-2:]:
            raise ValueError(
                f"UCB shortcut resolution {shortcut.shape[-2:]} does not match "
                f"upsampled feature resolution {x.shape[-2:]}"
            )
        x = torch.cat([x, shortcut], dim=1)
        x = self.conv1(x)
        return self.conv2(x)


class TwinLiteNetPlusDecoder(nn.Module):
    """Independent two-task decoder branch: UCB -> UCB -> USB."""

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
        self.ucb1 = UCB(
            model_config.post_pcaa_conv,
            model_config.first_ucb,
            model_config.input_channels,
        )
        self.ucb2 = UCB(
            model_config.first_ucb,
            model_config.second_ucb,
            model_config.input_channels,
        )
        self.usb = USB(model_config.second_ucb, model_config.usb_output)

    def forward(self, feature, inp1, inp2):
        h, w = feature.shape[-2:]
        if inp2.shape[-2:] != (h * 2, w * 2):
            raise ValueError(
                f"inp2 must be H/4 x W/4 for H/8 feature input, got {inp2.shape[-2:]}"
            )
        x = self.ucb1(feature, inp2)

        if inp1.shape[-2:] != (h * 4, w * 4):
            raise ValueError(
                f"inp1 must be H/2 x W/2 for H/8 feature input, got {inp1.shape[-2:]}"
            )
        x = self.ucb2(x, inp1)
        return self.usb(x)
