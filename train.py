"""Train a text detector with a chosen backbone on the SROIE dataset.

Usage:
    python train.py --config configs/mobilenet_v2_east.yaml
    python train.py --config configs/efficientnet_b0_east.yaml
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import SROIEDataset
from losses.east_loss import EASTLoss
from models.backbones.efficientnet import EfficientNetBackbone
from models.backbones.mobilenet import MobileNetBackbone
from models.detector import TextDetector
from models.heads.east_head import EASTHead
from models.necks.feature_merger import EASTNeck


# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_backbone(cfg: dict):
    arch    = cfg['model']['backbone']['arch']
    variant = cfg['model']['backbone']['variant']
    pre     = cfg['model']['backbone'].get('pretrained', True)
    if arch == 'mobilenet':
        return MobileNetBackbone(variant=variant, pretrained=pre)
    if arch == 'efficientnet':
        return EfficientNetBackbone(variant=variant, pretrained=pre)
    raise ValueError(f'Unknown backbone arch: {arch}')


# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    totals = {'total': 0.0, 'score': 0.0, 'geo': 0.0, 'angle': 0.0}

    for batch in tqdm(loader, desc='  train', leave=False):
        imgs          = batch['image'].to(device)
        score_target  = batch['score_map'].to(device)
        geo_target    = batch['geo_map'].to(device)
        train_mask    = batch['training_mask'].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred_score, pred_geo = model(imgs)
                losses = criterion(pred_score, pred_geo, score_target, geo_target, train_mask)
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_score, pred_geo = model(imgs)
            losses = criterion(pred_score, pred_geo, score_target, geo_target, train_mask)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        for k in totals:
            totals[k] += losses[k].item()

    n = max(len(loader), 1)
    return {k: v / n for k, v in totals.items()}


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     required=True, help='YAML config file')
    parser.add_argument('--output-dir', default='checkpoints')
    parser.add_argument('--resume',     default=None,  help='Checkpoint to resume from')
    args = parser.parse_args()

    cfg_path = Path(args.config)
    base_path = cfg_path.parent / 'base.yaml'
    cfg = {}
    if base_path.exists():
        with open(base_path) as f:
            cfg = yaml.safe_load(f) or {}
    with open(cfg_path) as f:
        override = yaml.safe_load(f) or {}
    override.pop('defaults', None)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **val}
        else:
            cfg[key] = val

    set_seed(cfg['train'].get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'

    # Output directory
    run_name = (
        f"{cfg['model']['backbone']['arch']}_"
        f"{cfg['model']['backbone']['variant']}"
    )
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=f'runs/{run_name}')

    # ---- Data ---------------------------------------------------------------
    train_ds = SROIEDataset(
        cfg['data']['root'],
        split='train',
        input_size=tuple(cfg['data']['input_size']),
        augment=cfg['data'].get('train_augment', True),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['train']['batch_size'],
        shuffle=True,
        num_workers=cfg['train']['num_workers'],
        pin_memory=device.type == 'cuda',
        drop_last=True,
    )

    # ---- Model --------------------------------------------------------------
    backbone = build_backbone(cfg)
    neck     = EASTNeck(backbone.out_channels, out_channels=cfg['model']['fpn_channels'])
    head     = EASTHead(cfg['model']['fpn_channels'])
    model    = TextDetector(backbone, neck, head).to(device)

    print(f'Model : {model.name}')
    print(f'Params: {model.num_parameters():,}')
    print(f'Device: {device}')

    # ---- Optimiser ----------------------------------------------------------
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg['train']['learning_rate'],
        weight_decay=cfg['train']['weight_decay'],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['train']['num_epochs']
    )
    criterion = EASTLoss(
        geo_weight=cfg['loss'].get('geo_weight', 1.0),
        angle_weight=cfg['loss'].get('angle_weight', 10.0),
    )
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch']
        print(f'Resumed from epoch {start_epoch}')

    # ---- Training loop ------------------------------------------------------
    for epoch in range(start_epoch, cfg['train']['num_epochs']):
        print(f'\nEpoch [{epoch + 1}/{cfg["train"]["num_epochs"]}]  '
              f'lr={scheduler.get_last_lr()[0]:.2e}')
        losses = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        scheduler.step()

        print(f'  loss={losses["total"]:.4f}  '
              f'score={losses["score"]:.4f}  '
              f'geo={losses["geo"]:.4f}  '
              f'angle={losses["angle"]:.4f}')

        writer.add_scalar('loss/total', losses['total'], epoch + 1)
        writer.add_scalar('loss/score', losses['score'], epoch + 1)
        writer.add_scalar('loss/geo',   losses['geo'],   epoch + 1)
        writer.add_scalar('loss/angle', losses['angle'], epoch + 1)
        writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch + 1)

        if (epoch + 1) % 10 == 0 or epoch == cfg['train']['num_epochs'] - 1:
            ckpt_path = out_dir / f'epoch_{epoch + 1:03d}.pth'
            torch.save({
                'epoch':     epoch + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'losses':    losses,
                'config':    cfg,
            }, ckpt_path)
            print(f'  Checkpoint → {ckpt_path}')

    writer.close()
    print('\nTraining finished.')


if __name__ == '__main__':
    main()
