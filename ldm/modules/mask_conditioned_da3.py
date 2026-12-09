"""Continuous, instance-conditioned DA3 adapter; no boundary targets or heads."""

import torch
from torch import nn
import torch.nn.functional as F

from ldm.models.experiment2_geometry import (
    ResidualBlock, DownBlock, UpBlock, GeometryFuse,
)


class MaskConditionedDA3Adapter(nn.Module):
    """Use the boundary predictor's trunk architecture, trained only by L_seg.

    The inputs are RGB, the target visible mask, and frozen DA3 layer-17
    features. The output is an unconstrained 32-channel continuous feature,
    not boundary logits/probabilities. No boundary-pretrained weights are used.
    """

    def __init__(self, geometry_channels=1024, base_channels=64, out_channels=32):
        super().__init__()
        c1, c2, c3, c4 = [base_channels * k for k in (1, 2, 4, 8)]
        self.geometry_channels = int(geometry_channels)
        self.out_channels = int(out_channels)
        self.stem = ResidualBlock(4, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.mid = ResidualBlock(c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.geom_stem = GeometryFuse(self.geometry_channels, c1)
        self.geom_mid = GeometryFuse(self.geometry_channels, c4)
        self.geom_up3 = GeometryFuse(self.geometry_channels, c3)
        self.feature_out = nn.Conv2d(c1, self.out_channels, 1)

    def forward(self, image, visible_mask, geometry):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("adapter RGB must be BCHW with three channels")
        if visible_mask.shape != (image.shape[0], 1, *image.shape[-2:]):
            raise ValueError("adapter requires an aligned per-instance visible mask")
        if geometry.ndim != 4 or geometry.shape[:2] != (
            image.shape[0], self.geometry_channels
        ):
            raise ValueError("adapter DA3 batch/channel mismatch")
        e1 = self.geom_stem(self.stem(torch.cat([image, visible_mask], 1)), geometry)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        mid = self.geom_mid(self.mid(e4), geometry)
        d3 = self.geom_up3(self.up3(mid, e3), geometry)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.feature_out(d1)
