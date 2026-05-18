"""Full text-detection pipeline: backbone → neck → head."""
import torch
import torch.nn as nn


class TextDetector(nn.Module):
    """Combines a backbone, a feature-merging neck, and a detection head.

    Args:
        backbone: any module with a `.name` property and `.out_channels` list.
        neck:     EASTNeck (or compatible).
        head:     EASTHead (or compatible).
    """

    def __init__(self, backbone: nn.Module, neck: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        fused = self.neck(features)
        return self.head(fused)      # (score, geo)

    @property
    def name(self) -> str:
        return f'{self.backbone.name}_EAST'

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
