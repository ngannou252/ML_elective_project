# MobileNet vs EfficientNet: Feature-Extraction Quality for Receipt Text Detection

ML Elective Project — comparing backbone feature quality for the task of detecting purchase items and prices from receipt photographs.

---

## Problem Statement

Given a receipt image, detect all text regions (shopping-list items and their prices). We use the **EAST** text-detection architecture (score map + RBOX geometry head) and replace only its backbone to isolate the effect of feature extraction. The comparison covers:

| Dimension | What is measured |
|-----------|-----------------|
| **Complexity** | Parameter count, GFLOPs |
| **Speed** | FPS / latency on CPU and GPU |
| **Feature statistics** | Mean activation, std, sparsity at strides 4/8/16/32 |
| **Discriminability** | Linear-probe accuracy (text pixel vs background) |
| **Detection quality** | Precision, Recall, H-mean on SROIE test set |

---

## Architecture

```
Receipt image [B, 3, H, W]
       │
┌──────▼──────────────────────────────────────────────────────┐
│  Backbone (MobileNet-v2 / v3  OR  EfficientNet-B0 … B4)    │
│  pretrained on ImageNet                                      │
│  → C2 (stride 4)   C3 (stride 8)                            │
│    C4 (stride 16)  C5 (stride 32)                           │
└──────┬──────────────────────────────────────────────────────┘
       │ [C2, C3, C4, C5]
┌──────▼──────────────────────────────────────────────────────┐
│  EASTNeck  (EAST-style top-down feature merging)            │
│  C5 → merge(C5,C4) → merge(C4,C3) → merge(C3,C2)           │
│  → fused feature map at stride 4                            │
└──────┬──────────────────────────────────────────────────────┘
       │ [B, 128, H/4, W/4]
┌──────▼──────────────────────────────────────────────────────┐
│  EASTHead                                                    │
│  → score_map [B, 1, H/4, W/4]  (sigmoid, text probability)  │
│  → geo_map   [B, 5, H/4, W/4]  (RBOX: top,right,bot,left,θ) │
└─────────────────────────────────────────────────────────────┘
```

**Loss**
- Score: Dice loss (handles class imbalance)
- Geometry: RBOX IoU loss on 4 distance channels
- Angle: cosine loss

---

## Dataset — SROIE

Download from the [ICDAR 2019 SROIE competition](https://rrc.cvc.uab.es/?ch=13).

Expected layout after extraction:

```
data/
└── SROIE/
    ├── train/
    │   ├── img/   ← 626 receipt images (.jpg)
    │   └── box/   ← annotations (.txt, one quad per line)
    └── test/
        ├── img/   ← 347 images
        └── box/
```

Annotation format (8 coords + transcription):
```
x1,y1,x2,y2,x3,y3,x4,y4,TEXT
```

---

## Installation

```bash
pip install -r requirements.txt
```

> GPU recommended; CPU-only works but training is slow.

---

## Quick Start

### 1. Backbone comparison (no dataset needed)

Runs complexity + speed tests immediately; adds feature statistics and linear probe when `--data-dir` points to SROIE:

```bash
python compare_backbones.py
# or with dataset:
python compare_backbones.py --data-dir data/SROIE --n-images 200
```

Compare specific variants:
```bash
python compare_backbones.py --mobilenet v3_large --efficientnet b4
```

Results land in `results/comparison/`:
- `comparison_results.json` — all numeric metrics
- `comparison_table.png`   — rendered summary table
- `feature_statistics.png` — mean/std/sparsity plots per scale
- `*_feat_maps.png`        — feature channel grids

### 2. Train

```bash
# MobileNet-v2 backbone
python train.py --config configs/mobilenet_v2_east.yaml

# EfficientNet-B0 backbone
python train.py --config configs/efficientnet_b0_east.yaml
```

Checkpoints are saved every 10 epochs under `checkpoints/<backbone>/`.

### 3. Evaluate & compare trained models

```bash
python evaluate.py \
    --checkpoints checkpoints/mobilenet_v2/epoch_100.pth \
                  checkpoints/efficientnet_b0/epoch_100.pth \
    --data-dir data/SROIE
```

---

## Project Structure

```
ML_elective_project/
├── configs/
│   ├── base.yaml
│   ├── mobilenet_v2_east.yaml
│   └── efficientnet_b0_east.yaml
├── data/
│   ├── dataset.py          ← SROIEDataset + EAST target generation
│   └── transforms.py       ← optional albumentations pipeline
├── models/
│   ├── backbones/
│   │   ├── mobilenet.py    ← MobileNetBackbone (v2, v3_small, v3_large)
│   │   └── efficientnet.py ← EfficientNetBackbone (B0–B4)
│   ├── necks/
│   │   └── feature_merger.py ← EASTNeck (top-down FPN)
│   ├── heads/
│   │   └── east_head.py    ← score + RBOX geometry outputs
│   └── detector.py         ← TextDetector (backbone + neck + head)
├── losses/
│   └── east_loss.py        ← Dice + IoU + cosine angle loss
├── utils/
│   ├── metrics.py          ← H-mean (ICDAR standard)
│   ├── postprocess.py      ← decode_predictions + NMS
│   └── visualization.py    ← feature map grids, stat plots, detection overlay
├── compare_backbones.py    ← MAIN comparison script
├── train.py
├── evaluate.py
└── requirements.txt
```

---

## Reproducibility

All random seeds are fixed in `train.py` via `set_seed()`. The linear probe in `compare_backbones.py` uses `np.random.default_rng(42)`. Pretrained ImageNet weights are downloaded automatically by torchvision on first run.

---

## Extending the Comparison

- **Add a new MobileNet variant**: add an entry to `_CONFIGS` in [models/backbones/mobilenet.py](models/backbones/mobilenet.py) and pass the correct return-node names.
- **Add EfficientNet-B5/B6/B7**: same pattern in [models/backbones/efficientnet.py](models/backbones/efficientnet.py).
- **Swap the detector head**: replace `EASTHead` with a DBNet-style head that produces a probability map and a threshold map; keep backbone + neck unchanged.
- **Add Grad-CAM**: hook into the neck output and back-propagate the score loss to visualise which image regions drive the backbone's response.

---

## Expected Results (indicative)

| Model | Params | GFLOPs | FPS CPU | Linear Probe Acc. |
|-------|--------|--------|---------|-------------------|
| MobileNet-v2 | ~3.4 M | ~3.1 | ~8 | ~0.82 |
| MobileNet-v3-Large | ~5.4 M | ~2.6 | ~10 | ~0.84 |
| EfficientNet-B0 | ~5.3 M | ~4.1 | ~6 | ~0.87 |
| EfficientNet-B4 | ~19 M | ~16 | ~2 | ~0.91 |

> These are pre-dataset estimates based on model capacity. Actual results depend on dataset, hardware, and training duration.

---

## References

- Zhou et al., *EAST: An Efficient and Accurate Scene Text Detector*, CVPR 2017
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018
- Howard et al., *Searching for MobileNetV3*, ICCV 2019
- Tan & Le, *EfficientNet: Rethinking Model Scaling for CNNs*, ICML 2019
- Huang et al., *ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE)*, ICDAR 2019
