"""MobileNet backbone wrapper for multi-scale feature extraction."""
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    MobileNet_V2_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
)
from torchvision.models.feature_extraction import create_feature_extractor

# Return nodes chosen to give approx. strides 4, 8, 16, 32 from the input.
# Node names match torchvision's internal module hierarchy.
_CONFIGS = {
    'v2': {
        'factory': models.mobilenet_v2,
        'weights': MobileNet_V2_Weights.DEFAULT,
        'nodes': {
            'features.3':  'c2',   # stride  4  — 24 ch
            'features.6':  'c3',   # stride  8  — 32 ch
            'features.13': 'c4',   # stride 16  — 96 ch
            'features.18': 'c5',   # stride 32  — 1280 ch
        },
    },
    'v3_large': {
        'factory': models.mobilenet_v3_large,
        'weights': MobileNet_V3_Large_Weights.DEFAULT,
        'nodes': {
            'features.3':  'c2',   # stride  4  — 24 ch
            'features.6':  'c3',   # stride  8  — 40 ch
            'features.12': 'c4',   # stride 16  — 112 ch
            'features.16': 'c5',   # stride 32  — 960 ch
        },
    },
    'v3_small': {
        'factory': models.mobilenet_v3_small,
        'weights': MobileNet_V3_Small_Weights.DEFAULT,
        'nodes': {
            'features.1': 'c2',    # stride  4  — 16 ch
            'features.3': 'c3',    # stride  8  — 24 ch
            'features.8': 'c4',    # stride 16  — 48 ch
            'features.12': 'c5',   # stride 32  — 576 ch
        },
    },
}


class MobileNetBackbone(nn.Module):
    """Multi-scale feature extractor based on MobileNet.

    Returns four feature maps at strides [4, 8, 16, 32] relative to input.
    Output channel counts are auto-detected via a dummy forward pass.
    """

    def __init__(self, variant: str = 'v2', pretrained: bool = True):
        super().__init__()
        cfg = _CONFIGS[variant]
        weights = cfg['weights'] if pretrained else None
        base = cfg['factory'](weights=weights)
        self._nodes = cfg['nodes']
        self.extractor = create_feature_extractor(base, self._nodes)
        self.variant = variant

        # Auto-detect output channel sizes
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 640, 640)
            out = self.extractor(dummy)
        self.out_channels: list[int] = [out[k].shape[1] for k in ['c2', 'c3', 'c4', 'c5']]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.extractor(x)
        return [feats['c2'], feats['c3'], feats['c4'], feats['c5']]

    @property
    def name(self) -> str:
        return f'MobileNet-{self.variant}'
