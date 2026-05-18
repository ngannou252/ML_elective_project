"""Convert raw EAST model outputs to bounding-box predictions."""
import numpy as np

try:
    from shapely.geometry import Polygon
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False


def _restore_boxes(origins: np.ndarray, geo: np.ndarray) -> np.ndarray:
    """Convert pixel origins + RBOX geometry to [N, 4, 2] quad boxes.

    Args:
        origins: [N, 2] pixel (x, y) positions in the original image.
        geo:     [N, 5] — [top, right, bottom, left, angle].

    Returns:
        [N, 4, 2] rotated rectangle corners (clockwise from top-left).
    """
    top, right, bottom, left, angle = geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3], geo[:, 4]

    # Half-dimensions of the bounding box
    hw = (left + right) / 2
    hh = (top + bottom) / 2
    cx = origins[:, 0] - left + hw   # = origins[:,0] + (right - left)/2
    cy = origins[:, 1] - top  + hh

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # Template corners (relative to center, before rotation)
    corners_rel = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float32)  # [4,2]
    corners_rel = corners_rel[None, :, :] * np.stack([hw, hh], axis=-1)[:, None, :]   # [N, 4, 2]

    R = np.stack([
        np.stack([cos_a, -sin_a], axis=-1),
        np.stack([sin_a,  cos_a], axis=-1),
    ], axis=1)  # [N, 2, 2]

    # Rotate: [N, 4, 2] @ [N, 2, 2]^T  →  [N, 4, 2]
    rotated = corners_rel @ R.transpose(0, 2, 1)
    center  = np.stack([cx, cy], axis=-1)[:, None, :]   # [N, 1, 2]
    return rotated + center   # [N, 4, 2]


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.3) -> tuple:
    """Greedy IoU-based NMS for quad boxes."""
    if len(boxes) == 0:
        return boxes, scores

    order = np.argsort(scores)[::-1]
    boxes, scores = boxes[order], scores[order]
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)

    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if _HAS_SHAPELY:
            try:
                pi = Polygon(boxes[i]).buffer(0)
                for j in range(i + 1, len(boxes)):
                    if suppressed[j]:
                        continue
                    pj = Polygon(boxes[j]).buffer(0)
                    if pi.is_valid and pj.is_valid:
                        iou = pi.intersection(pj).area / (pi.union(pj).area + 1e-9)
                        if iou > threshold:
                            suppressed[j] = True
            except Exception:
                pass

    return boxes[keep], scores[keep]


def decode_predictions(
    score_map:       'torch.Tensor',   # [1, H, W]
    geo_map:         'torch.Tensor',   # [5, H, W]
    score_threshold: float = 0.9,
    nms_threshold:   float = 0.2,
    stride:          int   = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert model head outputs to quad bounding boxes.

    Returns:
        boxes:  [N, 4, 2]  (empty array if nothing detected)
        scores: [N]
    """
    score = score_map.squeeze(0).detach().cpu().float().numpy()
    geo   = geo_map.detach().cpu().float().numpy()

    ys, xs = np.where(score > score_threshold)
    if len(xs) == 0:
        return np.zeros((0, 4, 2), dtype=np.float32), np.array([])

    origins = np.stack([xs * stride + stride // 2,
                        ys * stride + stride // 2], axis=-1).astype(np.float32)
    geo_at  = geo[:, ys, xs].T   # [N, 5]
    scores_at = score[ys, xs]

    boxes = _restore_boxes(origins, geo_at)
    boxes, scores_at = _nms(boxes, scores_at, threshold=nms_threshold)
    return boxes.astype(np.float32), scores_at
