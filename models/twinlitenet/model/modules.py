"""Basic building blocks for TwinLiteNet (ESPNet-C encoder + decoder).

Naming follows the ESPNet / TwinLiteNet convention:
    C  = Conv, B = BatchNorm, R = PReLU. e.g. CBR = Conv -> BN -> PReLU.
"""
import torch
import torch.nn as nn

BN_EPS = 1e-3


class CBR(nn.Module):
    """Conv -> BatchNorm -> PReLU."""

    def __init__(self, n_in, n_out, k=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(n_in, n_out, k, stride=stride, padding=(k - 1) // 2, bias=False)
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class BR(nn.Module):
    """BatchNorm -> PReLU."""

    def __init__(self, n_out):
        super().__init__()
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        return self.act(self.bn(x))


class C(nn.Module):
    """Plain convolution (no norm, no activation)."""

    def __init__(self, n_in, n_out, k, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(n_in, n_out, k, stride=stride, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        return self.conv(x)


class CDilated(nn.Module):
    """Dilated convolution (no norm, no activation); keeps spatial size for stride=1."""

    def __init__(self, n_in, n_out, k, stride=1, d=1):
        super().__init__()
        padding = ((k - 1) // 2) * d
        self.conv = nn.Conv2d(n_in, n_out, k, stride=stride, padding=padding, bias=False, dilation=d)

    def forward(self, x):
        return self.conv(x)


class _ESPBase(nn.Module):
    """Shared reduce-split-transform-merge logic of the ESP module.

    Reduce to n = n_out // 5 channels, apply 5 parallel dilated convs
    (d = 1, 2, 4, 8, 16) and merge with hierarchical feature fusion (HFF):
    each branch output is summed with the previous ones to remove gridding artifacts.
    """

    def __init__(self, n_in, n_out, stride):
        super().__init__()
        n = n_out // 5
        n1 = n_out - 4 * n  # absorbs the remainder so channels always sum to n_out
        k = 3 if stride == 2 else 1
        self.c1 = C(n_in, n, k, stride)
        self.d1 = CDilated(n, n1, 3, 1, 1)
        self.d2 = CDilated(n, n, 3, 1, 2)
        self.d4 = CDilated(n, n, 3, 1, 4)
        self.d8 = CDilated(n, n, 3, 1, 8)
        self.d16 = CDilated(n, n, 3, 1, 16)

    def _merge(self, x):
        r = self.c1(x)
        d1, d2, d4, d8, d16 = self.d1(r), self.d2(r), self.d4(r), self.d8(r), self.d16(r)
        a1 = d2
        a2 = a1 + d4
        a3 = a2 + d8
        a4 = a3 + d16
        return torch.cat([d1, a1, a2, a3, a4], 1)


class DownSamplerB(_ESPBase):
    """ESP module with stride 2 (halves H and W)."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, stride=2)
        self.bn = nn.BatchNorm2d(n_out, eps=BN_EPS)
        self.act = nn.PReLU(n_out)

    def forward(self, x):
        return self.act(self.bn(self._merge(x)))


class DilatedParllelResidualBlockB(_ESPBase):
    """ESP module with stride 1 and an optional residual connection (n_in must equal n_out)."""

    def __init__(self, n_in, n_out, add=True):
        super().__init__(n_in, n_out, stride=1)
        self.bn = BR(n_out)
        self.add = add and (n_in == n_out)

    def forward(self, x):
        out = self._merge(x)
        if self.add:
            out = x + out
        return self.bn(out)


class InputProjectionA(nn.Module):
    """Repeated 3x3/stride-2 average pooling: downsamples the raw image by 2**times."""

    def __init__(self, times):
        super().__init__()
        self.pool = nn.ModuleList([nn.AvgPool2d(3, stride=2, padding=1) for _ in range(times)])

    def forward(self, x):
        for p in self.pool:
            x = p(x)
        return x
