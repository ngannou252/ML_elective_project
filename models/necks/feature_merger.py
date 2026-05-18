"""EAST-style top-down feature merging neck (FPN variant)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class _MergeBlock(nn.Module):
    """Merge a top-down feature with a lateral feature via concat → reduce → refine."""

    def __init__(self, top_ch: int, lat_ch: int, out_ch: int):
        super().__init__()
        self.reduce = _ConvBNReLU(top_ch + lat_ch, out_ch, kernel_size=1, padding=0)
        self.refine = _ConvBNReLU(out_ch, out_ch)

    def forward(self, top: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        top_up = F.interpolate(top, size=lateral.shape[2:], mode='bilinear', align_corners=False)
        return self.refine(self.reduce(torch.cat([lateral, top_up], dim=1)))


class EASTNeck(nn.Module):
    """Merges [C2, C3, C4, C5] feature maps top-down into a single P2-resolution map.

    Args:
        in_channels: list of four ints — output channels from backbone at strides [4,8,16,32].
        out_channels: number of output channels of the merged feature map.
    """

    def __init__(self, in_channels: list[int], out_channels: int = 128):
        super().__init__()
        c2, c3, c4, c5 = in_channels

        self.merge_5_4 = _MergeBlock(c5, c4, c4)
        self.merge_4_3 = _MergeBlock(c4, c3, c3)
        self.merge_3_2 = _MergeBlock(c3, c2, c2)
        self.out_conv  = _ConvBNReLU(c2, out_channels)
        self.out_channels = out_channels

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        c2, c3, c4, c5 = features   # strides: 4, 8, 16, 32
        p4 = self.merge_5_4(c5, c4)
        p3 = self.merge_4_3(p4, c3)
        p2 = self.merge_3_2(p3, c2)
        return self.out_conv(p2)     # stride-4 feature map
