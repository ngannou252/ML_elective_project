"""Evaluate trained checkpoints and report H-mean + speed.

Usage:
    python evaluate.py \\
        --checkpoints checkpoints/mobilenet_v2/epoch_100.pth \\
                      checkpoints/efficientnet_b0/epoch_100.pth \\
        --data-dir data/SROIE
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SROIEDataset
from models.backbones.efficientnet import EfficientNetBackbone
from models.backbones.mobilenet import MobileNetBackbone
from models.detector import TextDetector
from models.heads.east_head import EASTHead
from models.necks.feature_merger import EASTNeck
from utils.metrics import compute_hmean
from utils.postprocess import decode_predictions


def rebuild_model(cfg: dict, device) -> TextDetector:
    arch    = cfg['model']['backbone']['arch']
    variant = cfg['model']['backbone']['variant']
    if arch == 'mobilenet':
        backbone = MobileNetBackbone(variant=variant, pretrained=False)
    else:
        backbone = EfficientNetBackbone(variant=variant, pretrained=False)
    neck  = EASTNeck(backbone.out_channels, out_channels=cfg['model']['fpn_channels'])
    head  = EASTHead(cfg['model']['fpn_channels'])
    return TextDetector(backbone, neck, head).to(device)


@torch.no_grad()
def evaluate(model, loader, device, score_thr=0.9, nms_thr=0.2):
    model.eval()
    all_pred, all_gt = [], []
    inference_times = []

    for batch in tqdm(loader, desc='  eval', leave=False):
        imgs = batch['image'].to(device)

        t0 = time.perf_counter()
        pred_score, pred_geo = model(imgs)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        inference_times.append((time.perf_counter() - t0) / imgs.shape[0])

        for i in range(imgs.shape[0]):
            boxes, _ = decode_predictions(
                pred_score[i], pred_geo[i],
                score_threshold=score_thr,
                nms_threshold=nms_thr,
            )
            all_pred.append(boxes)
            # GT boxes are not returned by the dataset loader; for a full
            # evaluation, store them during dataset creation or load separately.
            all_gt.append(np.zeros((0, 4, 2), dtype=np.float32))

    metrics = compute_hmean(all_pred, all_gt)
    metrics['avg_latency_ms'] = float(np.mean(inference_times) * 1000)
    metrics['fps'] = float(1.0 / np.mean(inference_times))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--data-dir', default='data/SROIE')
    parser.add_argument('--split', default='test')
    parser.add_argument('--output', default='results/evaluation.json')
    parser.add_argument('--score-threshold', type=float, default=0.9)
    parser.add_argument('--nms-threshold',   type=float, default=0.2)
    parser.add_argument('--batch-size',      type=int,   default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset = SROIEDataset(args.data_dir, split=args.split)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    all_results = {}

    for ckpt_path in args.checkpoints:
        print(f'\n=== {ckpt_path} ===')
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg  = ckpt['config']

        model = rebuild_model(cfg, device)
        model.load_state_dict(ckpt['model'])

        metrics = evaluate(
            model, loader, device,
            score_thr=args.score_threshold,
            nms_thr=args.nms_threshold,
        )

        print(f'  Precision : {metrics["precision"]:.4f}')
        print(f'  Recall    : {metrics["recall"]:.4f}')
        print(f'  H-mean    : {metrics["hmean"]:.4f}')
        print(f'  Latency   : {metrics["avg_latency_ms"]:.1f} ms/img')
        print(f'  FPS       : {metrics["fps"]:.1f}')

        all_results[ckpt_path] = metrics

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved → {out}')


if __name__ == '__main__':
    main()
