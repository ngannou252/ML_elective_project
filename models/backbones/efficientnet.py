"""EfficientNet backbone wrapper for multi-scale feature extraction."""
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B0_Weights,
    EfficientNet_B1_Weights,
    EfficientNet_B2_Weights,
    EfficientNet_B3_Weights,
    EfficientNet_B4_Weights,
)
from torchvision.models.feature_extraction import create_feature_extractor

# EfficientNet-Bx in torchvision shares the same `features` index structure.
# features[2] ≈ stride 4, features[3] ≈ stride 8,
# features[5] ≈ stride 16, features[8] = final 1×1 conv (stride 32).
_SHARED_NODES = {
    'features.2': 'c2',
    'features.3': 'c3',
    'features.5': 'c4',
    'features.8': 'c5',
}

_CONFIGS = {
    'b0': {'factory': models.efficientnet_b0, 'weights': EfficientNet_B0_Weights.DEFAULT},
    'b1': {'factory': models.efficientnet_b1, 'weights': EfficientNet_B1_Weights.DEFAULT},
    'b2': {'factory': models.efficientnet_b2, 'weights': EfficientNet_B2_Weights.DEFAULT},
    'b3': {'factory': models.efficientnet_b3, 'weights': EfficientNet_B3_Weights.DEFAULT},
    'b4': {'factory': models.efficientnet_b4, 'weights': EfficientNet_B4_Weights.DEFAULT},
}


class EfficientNetBackbone(nn.Module):
    """Multi-scale feature extractor based on EfficientNet.

    Returns four feature maps at strides [4, 8, 16, 32] relative to input.
    Output channel counts vary by variant and are auto-detected.
    """

    def __init__(self, variant: str = 'b0', pretrained: bool = True):
        super().__init__()
        cfg = _CONFIGS[variant]
        weights = cfg['weights'] if pretrained else None
        base = cfg['factory'](weights=weights)
        self.extractor = create_feature_extractor(base, _SHARED_NODES)
        self.variant = variant

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 640, 640)
            out = self.extractor(dummy)
        self.out_channels: list[int] = [out[k].shape[1] for k in ['c2', 'c3', 'c4', 'c5']]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.extractor(x)
        return [feats['c2'], feats['c3'], feats['c4'], feats['c5']]

    @property
    def name(self) -> str:
        return f'EfficientNet-{self.variant}'
