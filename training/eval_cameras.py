"""Test MODA of trained checkpoints with every camera, then with each camera switched off.

Labels stay complete: a person seen mostly by the missing camera still counts as a miss. Concat checkpoints are
only evaluated with all cameras, because their head is tied to the training views.

    python -m training.eval_cameras --dataset <WaveTrack> --ckpt checkpoints/mvdet_wave_meanmax_full_e10.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multiview_detector.models.checkpoint import load_checkpoint, load_detector  # noqa: E402
from multiview_detector.utils.heatmap import decode  # noqa: E402
from multiview_detector.utils.metrics import moda_modp  # noqa: E402
from multiview_detector.utils.projection import camera_grids  # noqa: E402
from subset_data import ImageSubsetRecording  # noqa: E402
from training.frame_cache import CachedImages, subset_cache  # noqa: E402
from training.labels import chronological_split, ground_points, load_people  # noqa: E402
from training.train_lite import gpu_batch, in_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--cache-dir', default=str(ROOT / 'data' / 'cache'))
    ap.add_argument('--train-ratio', type=float, default=0.8)
    ap.add_argument('--max-frames', type=int, default=None, help='smoke tests: use only the first N labelled frames')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=None, help='JSON with the full metrics')
    args = ap.parse_args()
    device = torch.device(args.device)
    rec = ImageSubsetRecording(args.dataset)
    names = [cam.name for cam in rec.cams]
    people = load_people(rec)
    frames = sorted(f for f in people if all(rec.image_path(k, f).is_file() for k in range(len(names))))
    frames = frames[:args.max_frames]
    test = chronological_split(frames, args.train_ratio)[1]
    results = {}
    print(f'{"checkpoint":44s} {"all":>6s} ' + ' '.join(f'{"-" + n:>6s}' for n in names) + '   (MODA %)')
    for path in map(Path, args.ckpt):
        ckpt = load_checkpoint(path)
        if list(ckpt['cams']) != names:
            raise ValueError(f'{path}: trained view order {ckpt["cams"]} differs from the dataset order {names}')
        model, grid = load_detector(ckpt, device, view_count=len(names))
        images = CachedImages(subset_cache(rec, frames, tuple(ckpt['img_size']), Path(args.cache_dir) / rec.name))
        grids = camera_grids(rec.cams, grid).to(device)
        gts = [in_grid(ground_points(people[f], rec.roi), grid) for f in test]
        every = list(range(len(names)))
        subsets = {'all': every}
        if model.fusion != 'concat':
            subsets.update({f'-{name}': [j for j in every if j != k] for k, name in enumerate(names)})
        dets = {key: [] for key in subsets}
        for i in range(len(frames) - len(test), len(frames)):
            x, g = gpu_batch(images[i:i + 1], device, False, grids)
            for key, keep in subsets.items():
                with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == 'cuda'):
                    heat = model(x[:, keep], g[:, keep]).float().sigmoid()[0, 0].cpu()
                dets[key].append(decode(heat, grid, ckpt['thresh']))
        images.close()
        results[path.stem] = {key: moda_modp(d, gts) for key, d in dets.items()}
        row = [results[path.stem].get(key) for key in ('all', *(f'-{n}' for n in names))]
        print(f'{path.stem:44s} ' + ' '.join(f'{m["MODA"] * 100:6.1f}' if m else f'{"n/a":>6s}' for m in row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
