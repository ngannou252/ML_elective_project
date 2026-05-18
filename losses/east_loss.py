"""EAST multi-task loss: balanced dice loss on score + IoU + angle on geometry."""
import torch
import torch.nn as nn


def _dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Binary dice loss over all elements."""
    p = pred.reshape(-1)
    t = target.reshape(-1)
    intersection = (p * t).sum()
    return 1.0 - (2.0 * intersection + eps) / (p.sum() + t.sum() + eps)


def _iou_loss_rbox(
    pred_dist:   torch.Tensor,   # [B, 4, H, W]  predicted [top, right, bottom, left]
    target_dist: torch.Tensor,   # [B, 4, H, W]
    pos_mask:    torch.Tensor,   # [B, 1, H, W]  1 where text
    eps: float = 1e-6,
) -> torch.Tensor:
    d1p, d2p, d3p, d4p = pred_dist.unbind(dim=1)
    d1t, d2t, d3t, d4t = target_dist.unbind(dim=1)

    area_pred   = (d1p + d3p) * (d2p + d4p)
    area_target = (d1t + d3t) * (d2t + d4t)

    inter_h = (torch.min(d1p, d1t) + torch.min(d3p, d3t)).clamp(min=0)
    inter_w = (torch.min(d2p, d2t) + torch.min(d4p, d4t)).clamp(min=0)
    inter   = inter_h * inter_w
    union   = (area_pred + area_target - inter).clamp(min=eps)

    iou  = (inter / union).clamp(min=eps, max=1.0)
    loss = -torch.log(iou)

    mask = pos_mask.squeeze(1)
    return (loss * mask).sum() / (mask.sum() + eps)


class EASTLoss(nn.Module):
    """Weighted sum of score dice loss, geometry IoU loss, and angle loss.

    Args:
        geo_weight:   weight for the RBOX distance IoU loss.
        angle_weight: weight for the cosine angle loss.
    """

    def __init__(self, geo_weight: float = 1.0, angle_weight: float = 10.0):
        super().__init__()
        self.geo_weight   = geo_weight
        self.angle_weight = angle_weight

    def forward(
        self,
        pred_score:    torch.Tensor,   # [B, 1, H, W]
        pred_geo:      torch.Tensor,   # [B, 5, H, W]
        target_score:  torch.Tensor,   # [B, 1, H, W]
        target_geo:    torch.Tensor,   # [B, 5, H, W]
        training_mask: torch.Tensor,   # [B, 1, H, W]  ignore mask
    ) -> dict[str, torch.Tensor]:

        # Score loss — computed only inside the training mask
        score_loss = _dice_loss(
            pred_score   * training_mask,
            target_score * training_mask,
        )

        pos = target_score   # [B, 1, H, W]

        # Geometry distance IoU loss (positive pixels only)
        geo_loss = _iou_loss_rbox(pred_geo[:, :4], target_geo[:, :4], pos)

        # Angle cosine loss (positive pixels only)
        angle_pred = pred_geo[:, 4]
        angle_gt   = target_geo[:, 4]
        angle_diff = 1.0 - torch.cos(angle_pred - angle_gt)
        angle_loss = (angle_diff * pos.squeeze(1)).sum() / (pos.sum() + 1e-6)

        total = score_loss + self.geo_weight * geo_loss + self.angle_weight * angle_loss

        return {
            'total': total,
            'score': score_loss.detach(),
            'geo':   geo_loss.detach(),
            'angle': angle_loss.detach(),
        }
