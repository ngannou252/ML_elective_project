"""EAST detection head: predicts a text-presence score map and RBOX geometry."""
import math

import torch
import torch.nn as nn


class _Branch(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int):
        mid = max(in_ch // 4, 16)
        super().__init__(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 1),
        )


class EASTHead(nn.Module):
    """Produces:
        score — [B, 1, H, W]  sigmoid probability of text presence
        geo   — [B, 5, H, W]  RBOX: [top, right, bottom, left] distances + angle

    Args:
        in_channels:   channels of the input feature map from the neck.
        max_distance:  maximum distance value the network can predict (pixels).
    """

    def __init__(self, in_channels: int, max_distance: float = 512.0):
        super().__init__()
        self.max_distance = max_distance

        self.score_branch = nn.Sequential(_Branch(in_channels, 1), nn.Sigmoid())
        self.geo_branch   = nn.Sequential(_Branch(in_channels, 4), nn.Sigmoid())
        self.angle_branch = nn.Sequential(_Branch(in_channels, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor):
        score = self.score_branch(x)                               # [B,1,H,W]  in (0,1)
        geo_dist = self.geo_branch(x) * self.max_distance          # [B,4,H,W]  in (0, max_dist)
        angle = (self.angle_branch(x) - 0.5) * (math.pi / 2)      # [B,1,H,W]  in (-π/4, π/4)
        geo = torch.cat([geo_dist, angle], dim=1)                  # [B,5,H,W]
        return score, geo
