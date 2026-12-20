"""Partial Class Activation Attention for TwinLiteNet+."""

import torch
import torch.nn as nn
import torch.nn.functional as F


BN_EPS = 1e-3


def patch_split(x, bin_size):
    """(B,C,H,W) -> (B,bh*bw,rH,rW,C)."""
    batch, channels, height, width = x.shape
    bin_h, bin_w = bin_size
    if height % bin_h or width % bin_w:
        raise ValueError(
            f"Feature map {height}x{width} must be divisible by patch size {bin_h}x{bin_w}"
        )

    reduced_h = height // bin_h
    reduced_w = width // bin_w
    out = x.view(batch, channels, bin_h, reduced_h, bin_w, reduced_w)
    out = out.permute(0, 2, 4, 3, 5, 1).contiguous()
    return out.view(batch, bin_h * bin_w, reduced_h, reduced_w, channels)


def patch_recover(x, bin_size):
    """(B,bh*bw,rH,rW,C) -> (B,C,H,W)."""
    batch, patches, reduced_h, reduced_w, channels = x.shape
    bin_h, bin_w = bin_size
    if patches != bin_h * bin_w:
        raise ValueError("Patch count does not match the requested bin size")

    out = x.view(batch, bin_h, bin_w, reduced_h, reduced_w, channels)
    out = out.permute(0, 5, 1, 3, 2, 4).contiguous()
    return out.view(batch, channels, reduced_h * bin_h, reduced_w * bin_w)


class GCN(nn.Module):
    """Official PCAA graph convolution over local class representations."""

    def __init__(self, num_node, num_channel):
        super().__init__()
        self.conv1 = nn.Conv2d(num_node, num_node, kernel_size=1, bias=False)
        self.relu = nn.PReLU(num_node)
        self.conv2 = nn.Linear(num_channel, num_channel, bias=False)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out + x)
        return self.conv2(out)


class PCAA(nn.Module):
    """Partial Class Activation Attention, reproducing the official CAAM math."""

    def __init__(self, feat_in, bin_size=(2, 4), num_classes=None):
        super().__init__()
        if feat_in < 2:
            raise ValueError("PCAA requires at least 2 feature channels")

        self.feat_in = feat_in
        self.feat_inner = feat_in // 2
        self.bin_size = bin_size
        self.num_classes = feat_in if num_classes is None else num_classes

        self.conv_cam = nn.Conv2d(feat_in, self.num_classes, kernel_size=1)
        self.pool_cam = nn.AdaptiveAvgPool2d(bin_size)
        self.sigmoid = nn.Sigmoid()

        bin_num = bin_size[0] * bin_size[1]
        self.gcn = GCN(bin_num, feat_in)
        self.fuse = nn.Conv2d(bin_num, 1, kernel_size=1)
        self.proj_query = nn.Linear(feat_in, self.feat_inner)
        self.proj_key = nn.Linear(feat_in, self.feat_inner)
        self.proj_value = nn.Linear(feat_in, self.feat_inner)

        self.conv_out = nn.Sequential(
            nn.Conv2d(self.feat_inner, feat_in, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_in, eps=BN_EPS),
            nn.PReLU(feat_in),
        )
        self.relu = nn.PReLU(1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        if channels != self.feat_in:
            raise ValueError(
                f"PCAA expected {self.feat_in} channels, received {channels}"
            )

        residual = x
        bin_h, bin_w = self.bin_size
        pad_h = (-height) % bin_h
        pad_w = (-width) % bin_w
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        cam = self.conv_cam(x)
        cls_score = self.sigmoid(self.pool_cam(cam))

        cam_patches = patch_split(cam, self.bin_size)
        x_patches = patch_split(x, self.bin_size)

        patch_h = cam_patches.shape[2]
        patch_w = cam_patches.shape[3]
        cam_flat = cam_patches.reshape(
            batch, -1, patch_h * patch_w, self.num_classes
        )
        x_flat = x_patches.reshape(
            batch, -1, patch_h * patch_w, channels
        )

        bin_confidence = cls_score.reshape(
            batch, self.num_classes, -1
        ).transpose(1, 2).unsqueeze(3)
        pixel_confidence = F.softmax(cam_flat, dim=2)

        local_feats = torch.matmul(
            pixel_confidence.transpose(2, 3), x_flat
        ) * bin_confidence
        local_feats = self.gcn(local_feats)

        global_feats = self.fuse(local_feats)
        global_feats = self.relu(global_feats).repeat(
            1, x_flat.shape[1], 1, 1
        )

        query = self.proj_query(x_flat)
        key = self.proj_key(local_feats)
        value = self.proj_value(global_feats)

        affinity = torch.matmul(query, key.transpose(2, 3))
        affinity = F.softmax(affinity, dim=-1)
        out = torch.matmul(affinity, value)
        out = out.reshape(
            batch,
            -1,
            patch_h,
            patch_w,
            self.feat_inner,
        )
        out = patch_recover(out, self.bin_size)
        out = self.conv_out(out)[..., :height, :width]
        return residual + out
