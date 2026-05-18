import cv2
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset


class SROIEDataset(Dataset):
    """SROIE Task 1 — Receipt text detection.

    Directory layout expected:
        root/
          train/img/*.jpg   train/box/*.txt
          test/img/*.jpg    test/box/*.txt

    Annotation format (one line per text region):
        x1,y1,x2,y2,x3,y3,x4,y4,transcription
    """

    _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    _STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __init__(self, root, split='train', input_size=(640, 640), augment=False):
        self.root = Path(root)
        self.split = split
        self.input_size = input_size  # (H, W)
        self.augment = augment

        img_dir = self.root / split / 'img'
        box_dir = self.root / split / 'box'

        self.samples = []
        for img_path in sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png')):
            box_path = box_dir / (img_path.stem + '.txt')
            if box_path.exists():
                self.samples.append((img_path, box_path))

        if not self.samples:
            raise FileNotFoundError(
                f'No samples found in {img_dir}. '
                'Download SROIE dataset and place it under data/SROIE/.'
            )

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, box_path = self.samples[idx]

        image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]
        boxes = self._load_annotations(box_path)

        target_h, target_w = self.input_size
        scale_x = target_w / orig_w
        scale_y = target_h / orig_h
        image = cv2.resize(image, (target_w, target_h))

        if len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, :, 0] *= scale_x
            boxes[:, :, 1] *= scale_y

        if self.augment:
            image, boxes = self._augment(image, boxes)

        image_tensor = self._normalize(image)
        score_map, geo_map, training_mask = self._generate_targets(
            target_h, target_w, boxes
        )

        return {
            'image': image_tensor,
            'score_map': torch.from_numpy(score_map).unsqueeze(0),
            'geo_map': torch.from_numpy(geo_map),
            'training_mask': torch.from_numpy(training_mask).unsqueeze(0),
            'image_path': str(img_path),
        }

    # ------------------------------------------------------------------
    def _load_annotations(self, box_path):
        boxes = []
        with open(box_path, encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 8:
                    continue
                try:
                    coords = list(map(float, parts[:8]))
                except ValueError:
                    continue
                boxes.append(np.array(coords, dtype=np.float32).reshape(4, 2))
        return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4, 2), dtype=np.float32)

    def _normalize(self, image_np):
        tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float() / 255.0
        return (tensor - self._MEAN) / self._STD

    def _augment(self, image, boxes):
        """Minimal augmentation: random horizontal flip."""
        if np.random.rand() < 0.5:
            image = image[:, ::-1, :].copy()
            if len(boxes) > 0:
                w = image.shape[1]
                boxes = boxes.copy()
                boxes[:, :, 0] = w - boxes[:, :, 0]
        return image, boxes

    def _generate_targets(self, image_h, image_w, boxes, shrink_ratio=0.3):
        """Build EAST-style target maps at 1/4 resolution.

        Returns:
            score_map   [H/4, W/4]   — 1 inside shrunk text boxes
            geo_map     [5, H/4, W/4] — [top, right, bottom, left, angle]
            training_mask [H/4, W/4] — all-ones (reserved for ignore regions)
        """
        stride = 4
        fh = image_h // stride
        fw = image_w // stride

        score_map    = np.zeros((fh, fw), dtype=np.float32)
        geo_map      = np.zeros((5, fh, fw), dtype=np.float32)
        training_mask = np.ones((fh, fw), dtype=np.float32)

        # Pre-compute pixel-center coordinate grids
        ys = (np.arange(fh) * stride + stride // 2).reshape(-1, 1).astype(np.float32)  # [fh, 1]
        xs = (np.arange(fw) * stride + stride // 2).reshape(1, -1).astype(np.float32)  # [1, fw]

        for quad in boxes:
            x_min, x_max = quad[:, 0].min(), quad[:, 0].max()
            y_min, y_max = quad[:, 1].min(), quad[:, 1].max()

            if x_max <= x_min or y_max <= y_min:
                continue

            d = min(y_max - y_min, x_max - x_min) * shrink_ratio / 2

            # Shrunk box in feature-map coordinates
            r_x0 = max(0, int((x_min + d) / stride))
            r_x1 = min(fw, int((x_max - d) / stride) + 1)
            r_y0 = max(0, int((y_min + d) / stride))
            r_y1 = min(fh, int((y_max - d) / stride) + 1)

            if r_x1 <= r_x0 or r_y1 <= r_y0:
                continue

            score_map[r_y0:r_y1, r_x0:r_x1] = 1.0

            # Vectorised distance computation (broadcast [fh,1] × [1,fw])
            geo_map[0, r_y0:r_y1, r_x0:r_x1] = ys[r_y0:r_y1] - y_min   # top
            geo_map[1, r_y0:r_y1, r_x0:r_x1] = x_max - xs[:, r_x0:r_x1]  # right
            geo_map[2, r_y0:r_y1, r_x0:r_x1] = y_max - ys[r_y0:r_y1]   # bottom
            geo_map[3, r_y0:r_y1, r_x0:r_x1] = xs[:, r_x0:r_x1] - x_min  # left
            geo_map[4, r_y0:r_y1, r_x0:r_x1] = 0.0                        # angle (AABB → 0)

        return score_map, geo_map, training_mask
