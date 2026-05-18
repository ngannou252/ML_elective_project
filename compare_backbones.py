"""
compare_backbones.py — Core comparison script for the ML elective project.

Compares MobileNet and EfficientNet as feature-extraction backbones for
receipt text detection along four axes:

  1. Model complexity  — parameter count and FLOPs
  2. Inference speed   — FPS on CPU (and GPU if available)
  3. Feature statistics— mean activation, std, sparsity at each scale
  4. Feature discriminability — accuracy of a linear probe trained to separate
                                text pixels from background pixels

Usage (no dataset required for complexity + speed tests):
    python compare_backbones.py

Usage (full comparison with SROIE dataset):
    python compare_backbones.py --data-dir data/SROIE --n-images 100

Results are saved to results/comparison/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')

from models.backbones.mobilenet import MobileNetBackbone
from models.backbones.efficientnet import EfficientNetBackbone
from utils.visualization import plot_feature_statistics, plot_comparison_table, visualize_feature_maps

try:
    from thop import profile as thop_profile
    _HAS_THOP = True
except ImportError:
    _HAS_THOP = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


# ---------------------------------------------------------------------------
# Complexity
# ---------------------------------------------------------------------------

def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_flops(model: torch.nn.Module, input_size=(1, 3, 640, 640)):
    if not _HAS_THOP:
        return None
    dummy = torch.zeros(*input_size)
    try:
        flops, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        return int(flops)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------

def benchmark_speed(
    model: torch.nn.Module,
    input_size=(1, 3, 640, 640),
    n_warmup: int = 5,
    n_runs:   int = 30,
    device_str: str = 'cpu',
) -> tuple[float, float]:
    """Returns (fps, latency_ms)."""
    dev = torch.device(device_str)
    model = model.to(dev).eval()
    dummy = torch.zeros(*input_size, device=dev)

    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
        if dev.type == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(dummy)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    latency_ms = elapsed / n_runs * 1000
    fps = n_runs / elapsed
    model.cpu()
    return fps, latency_ms


# ---------------------------------------------------------------------------
# Feature statistics
# ---------------------------------------------------------------------------

def compute_feature_statistics(
    backbone: torch.nn.Module,
    images:   list,          # list of [3, H, W] tensors
    device:   torch.device,
) -> dict:
    """Compute per-scale mean, std, sparsity averaged over the image list."""
    backbone.eval().to(device)
    accum = {s: {'mean': [], 'std': [], 'sparsity': []} for s in ('c2', 'c3', 'c4', 'c5')}

    with torch.no_grad():
        for img in images:
            feats = backbone(img.unsqueeze(0).to(device))
            for i, key in enumerate(('c2', 'c3', 'c4', 'c5')):
                f = feats[i]
                accum[key]['mean'].append(f.mean().item())
                accum[key]['std'].append(f.std().item())
                accum[key]['sparsity'].append((f == 0).float().mean().item())

    backbone.cpu()
    return {
        k: {m: float(np.mean(v)) for m, v in vals.items()}
        for k, vals in accum.items()
    }


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------

def _extract_probe_features(backbone, dataloader, device) -> tuple[np.ndarray, np.ndarray]:
    """Collect (feature-vector, label) pairs for text / non-text pixels."""
    backbone.eval().to(device)
    X_list, y_list = [], []
    rng = np.random.default_rng(0)

    import torch.nn.functional as F
    from tqdm import tqdm

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f'  probe [{backbone.name}]', leave=False):
            imgs   = batch['image'].to(device)
            scores = batch['score_map']                    # [B, 1, H/4, W/4]
            feats  = backbone(imgs)                        # [c2 .. c5]

            feat = feats[2]                                # C4 — stride 16
            B, C, fH, fW = feat.shape
            sm = F.interpolate(scores, (fH, fW), mode='bilinear', align_corners=False)
            sm = sm.squeeze(1).numpy()                    # [B, fH, fW]

            for b in range(B):
                f_b = feat[b].cpu().numpy()               # [C, fH, fW]
                s_b = sm[b]
                pos_y, pos_x = np.where(s_b > 0.5)
                neg_y, neg_x = np.where(s_b < 0.1)
                n = min(64, len(pos_y), len(neg_y))
                if n == 0:
                    continue
                pi = rng.choice(len(pos_y), n, replace=False)
                ni = rng.choice(len(neg_y), n, replace=False)
                X_list.append(f_b[:, pos_y[pi], pos_x[pi]].T)   # [n, C]
                X_list.append(f_b[:, neg_y[ni], neg_x[ni]].T)
                y_list.extend([1] * n + [0] * n)

    backbone.cpu()
    return np.vstack(X_list), np.array(y_list)


def linear_probe(backbone, dataloader, device) -> dict:
    if not _HAS_SKLEARN:
        return {'linear_probe_accuracy': None}

    X, y = _extract_probe_features(backbone, dataloader, device)
    n = len(X)
    idx = np.random.default_rng(42).permutation(n)
    split = int(0.8 * n)
    X_tr, X_te = X[idx[:split]], X[idx[split:]]
    y_tr, y_te = y[idx[:split]], y[idx[split:]]

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    clf = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs', n_jobs=-1)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    return {'linear_probe_accuracy': float(acc)}


# ---------------------------------------------------------------------------
# Main comparison
# ---------------------------------------------------------------------------

def run_comparison(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print('Initialising backbones …')
    backbones = [
        MobileNetBackbone(variant=args.mobilenet,    pretrained=True),
        EfficientNetBackbone(variant=args.efficientnet, pretrained=True),
    ]

    results = {}

    for bb in backbones:
        print(f'\n{"=" * 55}')
        print(f'  {bb.name}')
        print(f'{"=" * 55}')

        n_params = count_parameters(bb)
        flops    = compute_flops(bb)
        fps_cpu, lat_cpu = benchmark_speed(bb, device_str='cpu', n_runs=20)

        fps_gpu, lat_gpu = None, None
        if torch.cuda.is_available():
            fps_gpu, lat_gpu = benchmark_speed(bb, device_str='cuda', n_runs=50)

        print(f'  Parameters : {n_params:,}')
        if flops:
            print(f'  GFLOPs     : {flops / 1e9:.2f}')
        print(f'  CPU        : {fps_cpu:.1f} FPS  ({lat_cpu:.1f} ms/img)')
        if fps_gpu:
            print(f'  GPU        : {fps_gpu:.1f} FPS  ({lat_gpu:.1f} ms/img)')
        print(f'  Channels   : {bb.out_channels}')

        results[bb.name] = {
            'parameters':       n_params,
            'gflops':           round(flops / 1e9, 3) if flops else None,
            'fps_cpu':          round(fps_cpu, 2),
            'latency_ms_cpu':   round(lat_cpu, 2),
            'fps_gpu':          round(fps_gpu, 2) if fps_gpu else None,
            'latency_ms_gpu':   round(lat_gpu, 2) if lat_gpu else None,
            'out_channels':     bb.out_channels,
        }

    # ---- Dataset-dependent metrics ----------------------------------------
    if args.data_dir and Path(args.data_dir).exists():
        from torch.utils.data import DataLoader
        from data.dataset import SROIEDataset

        ds = SROIEDataset(args.data_dir, split='test', input_size=(640, 640))
        n  = min(args.n_images, len(ds))
        subset = torch.utils.data.Subset(ds, list(range(n)))
        loader = DataLoader(subset, batch_size=4, shuffle=False, num_workers=0)
        sample_imgs = [ds[i]['image'] for i in range(min(20, n))]

        # Feature statistics
        print('\n--- Feature statistics ---')
        stats_dict = {}
        for bb in backbones:
            print(f'  {bb.name} …')
            stats = compute_feature_statistics(bb, sample_imgs, device)
            stats_dict[bb.name] = stats
            results[bb.name]['feature_stats'] = stats
            for scale, sv in stats.items():
                print(f'    {scale}: mean={sv["mean"]:.4f}  std={sv["std"]:.4f}  '
                      f'sparsity={sv["sparsity"]:.4f}')

        out_stat = plot_feature_statistics(stats_dict, out_dir)
        print(f'  Saved → {out_stat}')

        # Feature-map visualisation
        print('\n--- Feature-map visualisation ---')
        for bb in backbones:
            bb.to(device)
            vis_path = out_dir / f'{bb.name.replace(" ", "_")}_feat_maps.png'
            visualize_feature_maps(bb, sample_imgs[0].to(device), vis_path)
            bb.cpu()
            print(f'  Saved → {vis_path}')

        # Linear probe
        print('\n--- Linear probe (text vs background) ---')
        for bb in backbones:
            probe = linear_probe(bb, loader, device)
            results[bb.name].update(probe)
            acc = probe['linear_probe_accuracy']
            print(f'  {bb.name}: accuracy = {acc:.4f}' if acc else f'  {bb.name}: N/A')

    # ---- Summary table -------------------------------------------------------
    print('\n\n' + '=' * 70)
    print('COMPARISON SUMMARY')
    print('=' * 70)
    col_w = 26
    print(f'{"Metric":<32}', end='')
    for bb in backbones:
        print(f'{bb.name:<{col_w}}', end='')
    print()
    print('-' * (32 + col_w * len(backbones)))

    def _fmt(v):
        if v is None:
            return 'N/A'
        if isinstance(v, int):
            return f'{v:,}'
        return f'{v:.4f}'

    rows = [
        ('Parameters', 'parameters'),
        ('GFLOPs', 'gflops'),
        ('FPS (CPU)', 'fps_cpu'),
        ('Latency ms (CPU)', 'latency_ms_cpu'),
        ('FPS (GPU)', 'fps_gpu'),
        ('Linear probe acc.', 'linear_probe_accuracy'),
    ]
    for label, key in rows:
        print(f'{label:<32}', end='')
        for bb in backbones:
            print(f'{_fmt(results[bb.name].get(key)):<{col_w}}', end='')
        print()

    # Save JSON results
    out_json = out_dir / 'comparison_results.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nFull results → {out_json}')

    # Summary table image
    plot_comparison_table(results, out_dir)
    print(f'Table image  → {out_dir / "comparison_table.png"}')


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='MobileNet vs EfficientNet feature-extraction comparison'
    )
    parser.add_argument('--mobilenet',    default='v2',
                        choices=['v2', 'v3_small', 'v3_large'],
                        help='MobileNet variant')
    parser.add_argument('--efficientnet', default='b0',
                        choices=['b0', 'b1', 'b2', 'b3', 'b4'],
                        help='EfficientNet variant')
    parser.add_argument('--data-dir',    default='data/SROIE',
                        help='SROIE dataset root (optional)')
    parser.add_argument('--n-images',    type=int, default=200,
                        help='Max images to use for statistics / probe')
    parser.add_argument('--output-dir',  default='results/comparison')
    parser.add_argument('--device',      default='cuda', choices=['cpu', 'cuda'])
    args = parser.parse_args()

    run_comparison(args)


if __name__ == '__main__':
    main()
