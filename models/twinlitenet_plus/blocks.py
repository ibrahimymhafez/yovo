"""TwinLiteNet+ convolution and ESP/DESP building blocks."""

import torch
import torch.nn as nn


BN_EPS = 1e-3


class ConvBatchnormRelu(nn.Module):
    """Convolution followed by BatchNorm and PReLU."""

    def __init__(
        self,
        n_in,
        n_out,
        k_size=3,
        stride=1,
        groups=1,
        dropout_rate=0.0,
    ):
        super().__init__()
        padding = (k_size - 1) // 2
        self.conv = nn.Conv2d(
            n_in,
            n_out,
            k_size,
            stride=stride,
            padding=padding,
            bias=False,
            groups=groups,
        )
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class DilatedConv(nn.Module):
    """Dilated convolution without normalization or activation."""

    def __init__(self, n_in, n_out, k_size=3, stride=1, dilation=1, groups=1):
        super().__init__()
        padding = ((k_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(
            n_in,
            n_out,
            k_size,
            stride=stride,
            padding=padding,
            bias=False,
            dilation=dilation,
            groups=groups,
        )

    def forward(self, x):
        return self.conv(x)


class BatchnormRelu(nn.Module):
    """BatchNorm followed by PReLU."""

    def __init__(self, n_out):
        super().__init__()
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        return self.act(self.bn(x))


class DepthwiseSeparableConv(nn.Module):
    """Depthwise dilated convolution followed by a pointwise convolution."""

    def __init__(self, n_in, n_out, k_size=3, stride=1, dilation=1):
        super().__init__()
        padding = ((k_size - 1) // 2) * dilation
        self.depthwise = nn.Conv2d(
            n_in,
            n_in,
            k_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=n_in,
            bias=False,
        )
        self.pointwise = nn.Conv2d(n_in, n_out, 1, 1, 0, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class StrideESP(nn.Module):
    """Stride ESP downsampling block using the five-branch hierarchical fusion."""

    def __init__(self, n_in, n_out):
        super().__init__()
        n = n_out // 5
        n1 = n_out - 4 * n
        self.c1 = DilatedConv(n_in, n, 3, stride=2, dilation=1)
        self.d1 = DilatedConv(n, n1, 3, stride=1, dilation=1)
        self.d2 = DilatedConv(n, n, 3, stride=1, dilation=2)
        self.d4 = DilatedConv(n, n, 3, stride=1, dilation=4)
        self.d8 = DilatedConv(n, n, 3, stride=1, dilation=8)
        self.d16 = DilatedConv(n, n, 3, stride=1, dilation=16)
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        reduced = self.c1(x)
        d1 = self.d1(reduced)
        d2 = self.d2(reduced)
        d4 = d2 + self.d4(reduced)
        d8 = d4 + self.d8(reduced)
        d16 = d8 + self.d16(reduced)
        merged = torch.cat([d1, d2, d4, d8, d16], dim=1)
        return self.act(self.bn(merged))


class DepthwiseESP(nn.Module):
    """DESP block using depthwise dilated separable convolution branches."""

    def __init__(self, n_in, n_out, add=True):
        super().__init__()
        n = max(n_out // 5, 1)
        n1 = max(n_out - 4 * n, 1)
        self.c1 = DepthwiseSeparableConv(n_in, n, 1, 1, dilation=1)
        self.d1 = DepthwiseSeparableConv(n, n1, 3, 1, dilation=1)
        self.d2 = DepthwiseSeparableConv(n, n, 3, 1, dilation=2)
        self.d4 = DepthwiseSeparableConv(n, n, 3, 1, dilation=4)
        self.d8 = DepthwiseSeparableConv(n, n, 3, 1, dilation=8)
        self.d16 = DepthwiseSeparableConv(n, n, 3, 1, dilation=16)
        self.bn = BatchnormRelu(n_out)
        self.add = add and n_in == n_out

    def forward(self, x):
        reduced = self.c1(x)
        d1 = self.d1(reduced)
        d2 = self.d2(reduced)
        d4 = d2 + self.d4(reduced)
        d8 = d4 + self.d8(reduced)
        d16 = d8 + self.d16(reduced)
        merged = torch.cat([d1, d2, d4, d8, d16], dim=1)
        if self.add:
            merged = merged + x
        return self.bn(merged)


class AvgDownsampler(nn.Module):
    """Repeated 3x3 average pooling to project the RGB image to feature resolution."""

    def __init__(self, sampling_times):
        super().__init__()
        self.pool = nn.ModuleList(
            [nn.AvgPool2d(3, stride=2, padding=1) for _ in range(sampling_times)]
        )

    def forward(self, x):
        for pool in self.pool:
            x = pool(x)
        return x
