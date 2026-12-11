"""Measure detector inference speed the way the realtime demo runs it.

Same call as realtime_demo/engine.py: `model(images, grids)` under torch.inference_mode and CUDA
autocast (FP16), sigmoid on the logits, all cameras of a frame in one batch. Inputs are random
images at the training size with the real WaveTrack projection grids. Every candidate is timed in
interleaved rounds so thermal or clock changes of a laptop GPU affect all of them alike.

    python -m training.benchmark_speed --dataset F:/thesis_dataset/WaveTrack-003/WaveTrack
    python -m training.benchmark_speed --ckpt checkpoints/a.pt checkpoints/b.pt
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multiview_detector.models.lite import build_model  # noqa: E402
from multiview_detector.models.checkpoint import load_detector, load_checkpoint  # noqa: E402
from multiview_detector.utils.projection import BevGrid, camera_grids  # noqa: E402
from subset_data import ImageSubsetRecording  # noqa: E402

CANDIDATES = {
    'bevnet': ('bevnet', {}),
    'mvdet-lite': ('mvdet-lite', {}),
    'mvdet-lite/l4x0.5': ('mvdet-lite', {'backbone_keep': {'layer4': .5}}),
    'mvdet-lite/l4x0.25': ('mvdet-lite', {'backbone_keep': {'layer4': .25}}),
    'mvdet-lite/no-l4': ('mvdet-lite', {'backbone_keep': {'layer4': 0}}),
    'mvdetr-lite': ('mvdetr-lite', {}),
    'mvdetr-lite/l4x0.5': ('mvdetr-lite', {'backbone_keep': {'layer4': .5}}),
    'mvdetr-lite/l4x0.25': ('mvdetr-lite', {'backbone_keep': {'layer4': .25}}),
    'mvdetr-lite/no-l4': ('mvdetr-lite', {'backbone_keep': {'layer4': 0}}),
}


def gflops(model, images, grids):
    """Multiply-accumulates of convolutions/linear layers, counted with forward hooks."""
    total = [0]

    def hook(module, inputs, output):
        if isinstance(module, torch.nn.Conv2d):
            k = module.weight[0].numel()  # in/groups * kh * kw
            total[0] += output.numel() * k
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.inference_mode():
        model(images, grids)
    for h in handles:
        h.remove()
    return total[0] / 1e9


def time_model(model, images, grids, iters):
    device = images.device
    times = []
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == 'cuda'):
        for _ in range(iters):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(images, grids).float().sigmoid()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='F:/thesis_dataset/WaveTrack-003/WaveTrack')
    ap.add_argument('--candidates', nargs='*', default=list(CANDIDATES), help=f'any of {list(CANDIDATES)}')
    ap.add_argument('--ckpt', nargs='*', default=[], help='time trained checkpoints instead of candidates')
    ap.add_argument('--img-w', type=int, default=960)
    ap.add_argument('--bev-cell', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=1, help='frames per forward (all cameras of each)')
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--out', default=None, help='optional JSON report')
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    rec = ImageSubsetRecording(args.dataset)
    W, H = rec.cams[0].image_size
    size = (args.img_w, int(round(args.img_w * H / W / 8)) * 8)
    grid = BevGrid.covering([rec.roi], cell=args.bev_cell)
    models = {}
    if args.ckpt:
        for path in args.ckpt:
            model, ckpt_grid = load_detector(load_checkpoint(path), device)
            models[Path(path).name] = (model.eval(), ckpt_grid, tuple(load_checkpoint(path)['img_size']))
    else:
        for name in args.candidates:
            arch, config = CANDIDATES[name]
            config = dict(config)
            if arch == 'mvdet-lite':
                config['n_views'] = len(rec.cams)
            model = build_model(arch, grid.shape, pretrained=False, **config).to(device).eval()
            models[name] = (model, grid, size)
    report = {}
    inputs = {}
    for name, (model, g, s) in models.items():
        key = (s, tuple(vars(g).values()))
        if key not in inputs:
            images = torch.randn(args.batch, len(rec.cams), 3, s[1], s[0], device=device)
            grids = camera_grids(rec.cams, g).to(device)[None].expand(args.batch, -1, -1, -1, -1)
            inputs[key] = images, grids
        images, grids = inputs[key]
        params = sum(p.numel() for p in model.parameters())
        report[name] = dict(params_m=params / 1e6, gmac=gflops(model, images, grids), ms=[])
        time_model(model, images, grids, 5)  # warm-up / cuDNN autotune
    for _ in range(args.rounds):
        for name, (model, g, s) in models.items():
            images, grids = inputs[(s, tuple(vars(g).values()))]
            report[name]['ms'] += time_model(model, images, grids, args.iters)
    gpu = torch.cuda.get_device_name(0)
    print(f'{gpu} | input {size} x {len(rec.cams)} cams | batch {args.batch} frame(s) | BEV {grid.shape} '
          f'@ {args.bev_cell * 100:g} cm | torch {torch.__version__}')
    reference = statistics.median(report['bevnet']['ms']) if 'bevnet' in report else None
    print(f'{"model":24s} {"params M":>9s} {"GMAC":>8s} {"median ms":>10s} {"p90 ms":>8s} {"fps":>7s} {"vs BEVNet":>10s}')
    for name, r in report.items():
        ms = sorted(r['ms'])
        r['median_ms'] = statistics.median(ms)
        r['p90_ms'] = ms[int(.9 * (len(ms) - 1))]
        r['fps'] = 1000 * args.batch / r['median_ms']
        ratio = f'{reference / r["median_ms"]:.2f}x' if reference else '-'
        print(f'{name:24s} {r["params_m"]:9.2f} {r["gmac"]:8.1f} {r["median_ms"]:10.2f} {r["p90_ms"]:8.2f} '
              f'{r["fps"]:7.1f} {ratio:>10s}')
        del r['ms']
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(gpu=gpu, size=size, batch=args.batch, grid=list(grid.shape),
                                                  torch=torch.__version__, models=report), indent=2))


if __name__ == '__main__':
    main()
