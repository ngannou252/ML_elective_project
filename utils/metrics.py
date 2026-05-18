"""Text-detection evaluation: precision, recall, H-mean (standard ICDAR metric)."""
import numpy as np

try:
    from shapely.geometry import Polygon
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False


def _poly_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """IoU between two [4, 2] quadrilateral boxes."""
    if not _HAS_SHAPELY:
        raise ImportError('shapely is required for polygon IoU. pip install shapely')
    try:
        p1 = Polygon(box1).buffer(0)
        p2 = Polygon(box2).buffer(0)
        if not p1.is_valid or not p2.is_valid or p1.area == 0 or p2.area == 0:
            return 0.0
        return p1.intersection(p2).area / (p1.union(p2).area + 1e-9)
    except Exception:
        return 0.0


def compute_hmean(
    pred_boxes: list,     # list of [N_i, 4, 2] arrays
    gt_boxes:   list,     # list of [M_i, 4, 2] arrays
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute precision, recall and H-mean over a dataset.

    Each element of pred_boxes / gt_boxes is the collection of quad boxes
    (shape [N, 4, 2]) for a single image.

    Returns:
        dict with keys 'precision', 'recall', 'hmean'.
    """
    total_pred = sum(len(b) for b in pred_boxes)
    total_gt   = sum(len(b) for b in gt_boxes)
    tp = 0

    for preds, gts in zip(pred_boxes, gt_boxes):
        if len(preds) == 0 or len(gts) == 0:
            continue
        matched = set()
        for pred in preds:
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts):
                if j in matched:
                    continue
                iou = _poly_iou(pred, gt)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_threshold:
                tp += 1
                matched.add(best_j)

    precision = tp / (total_pred + 1e-9)
    recall    = tp / (total_gt   + 1e-9)
    hmean     = 2 * precision * recall / (precision + recall + 1e-9)
    return {'precision': precision, 'recall': recall, 'hmean': hmean}
