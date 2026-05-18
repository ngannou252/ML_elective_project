"""Visualization helpers for feature maps and detection results."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import torch


def visualize_feature_maps(
    backbone,
    image_tensor: torch.Tensor,
    save_path,
    scale_idx: int = 2,
    n_channels: int = 16,
):
    """Save a grid of feature-map activations for one backbone scale.

    Args:
        backbone:     a MobileNetBackbone or EfficientNetBackbone instance.
        image_tensor: [3, H, W] normalized input tensor (on CPU).
        save_path:    file path for the output PNG.
        scale_idx:    0=C2(s4), 1=C3(s8), 2=C4(s16), 3=C5(s32).
        n_channels:   how many channels to visualise.
    """
    scale_labels = ['C2 (stride 4)', 'C3 (stride 8)', 'C4 (stride 16)', 'C5 (stride 32)']
    backbone.eval()
    with torch.no_grad():
        feats = backbone(image_tensor.unsqueeze(0))
    feat = feats[scale_idx][0].cpu().numpy()  # [C, H, W]

    n = min(n_channels, feat.shape[0])
    cols = 8
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = np.array(axes).flatten()

    for i in range(n):
        f = feat[i]
        f = (f - f.min()) / (f.max() - f.min() + 1e-6)
        axes[i].imshow(f, cmap='viridis')
        axes[i].axis('off')
        axes[i].set_title(f'ch {i}', fontsize=7)

    for ax in axes[n:]:
        ax.axis('off')

    title = f'{backbone.name} — {scale_labels[scale_idx]}'
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_feature_statistics(stats_dict: dict, save_dir):
    """Bar + line charts comparing feature statistics across backbone variants.

    Args:
        stats_dict: {backbone_name: {scale: {metric: value}}} where scale ∈ {c2,c3,c4,c5}
                    and metric ∈ {mean, std, sparsity}.
        save_dir:   directory to save the PNG.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    scales = ['c2', 'c3', 'c4', 'c5']
    x_labels = ['Stride 4', 'Stride 8', 'Stride 16', 'Stride 32']
    metrics = ['mean', 'std', 'sparsity']
    titles  = ['Mean Activation', 'Activation Std Dev', 'Sparsity (frac. zeros)']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, metric, title in zip(axes, metrics, titles):
        for bname, bstats in stats_dict.items():
            values = [bstats[s][metric] for s in scales]
            ax.plot(x_labels, values, marker='o', linewidth=2, label=bname)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Feature Scale')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Backbone Feature Extraction Quality Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out = save_dir / 'feature_statistics.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    return out


def plot_comparison_table(results: dict, save_dir):
    """Render a summary table as a matplotlib figure."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    backbones = list(results.keys())
    metric_keys = ['parameters', 'fps_cpu', 'latency_ms_cpu',
                   'linear_probe_accuracy', 'hmean']
    metric_labels = ['Params', 'FPS (CPU)', 'Latency ms (CPU)',
                     'Linear Probe Acc.', 'H-mean (det.)']

    table_data = []
    for mk in metric_keys:
        row = [results[b].get(mk) for b in backbones]
        table_data.append(row)

    cell_text = []
    for row in table_data:
        cell_text.append([
            f'{v:,.0f}' if isinstance(v, (int, float)) and v > 100 else
            (f'{v:.4f}' if isinstance(v, float) else ('—' if v is None else str(v)))
            for v in row
        ])

    fig, ax = plt.subplots(figsize=(max(8, 3 * len(backbones)), 4))
    ax.axis('off')
    tbl = ax.table(
        cellText=cell_text,
        rowLabels=metric_labels,
        colLabels=backbones,
        cellLoc='center',
        loc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 1.8)
    ax.set_title('MobileNet vs EfficientNet — Summary', fontsize=13, pad=20, fontweight='bold')

    out = save_dir / 'comparison_table.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    return out


def draw_detections(image_bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Draw quad bounding boxes on a BGR image and return the result."""
    img = image_bgr.copy()
    for box, score in zip(boxes, scores):
        pts = box.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        x0, y0 = int(box[0, 0]), int(box[0, 1])
        cv2.putText(img, f'{score:.2f}', (x0, y0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img
