"""Instance-drop labels for WaveTrack in the folder layout frameDataset reads.

    python data_tools/make_wavetrack_drop.py --root Data/WaveTrack --ratio 60 --train_ratio 0.8 --seed 1

Writes {root}/drop_annotations/drop_{ratio}/annotations_positions/<frame>.json: the first
floor(train_ratio * n) labelled frames (chronological, as frameDataset splits them) keep a random
(1 - ratio) of their people, test frames are copied whole. The removed people go to
{root}/drop_annotations/drop_{ratio}/hidden.json ({frame: [positionID, ...]}), for probing.
The RNG is the instance mode of simulate_dropped_annotations.py: one stream per frame.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def drop_instances(people, ratio, frame, seed=1):
    n = len(people)
    n_drop = max(0, min(int(round(n * ratio)), n))
    if n == 0 or ratio <= 0 or n_drop == 0:
        return list(people), []
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame, int(round(ratio * 1000))]))
    dropped = set(rng.choice(n, size=n_drop, replace=False).tolist())
    return ([p for i, p in enumerate(people) if i not in dropped],
            [p for i, p in enumerate(people) if i in dropped])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--ratio', type=int, required=True)
    ap.add_argument('--train_ratio', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    src = Path(args.root) / 'annotations_positions'
    files = sorted((p for p in src.glob('*.json') if p.stem.isdigit()), key=lambda p: int(p.stem))
    split = int(len(files) * args.train_ratio)
    out = Path(args.root) / 'drop_annotations' / f'drop_{args.ratio}'
    (out / 'annotations_positions').mkdir(parents=True, exist_ok=True)
    hidden, total, removed = {}, 0, 0
    for i, path in enumerate(files):
        people = json.loads(path.read_text(encoding='utf-8-sig'))
        if i < split:
            kept, gone = drop_instances(people, args.ratio / 100, int(path.stem), args.seed)
            hidden[path.stem] = [p['positionID'] for p in gone]
            total, removed = total + len(people), removed + len(gone)
        else:
            kept = people
        (out / 'annotations_positions' / path.name).write_text(json.dumps(kept), encoding='utf-8')
    (out / 'hidden.json').write_text(json.dumps(dict(
        ratio=args.ratio, seed=args.seed, train_ratio=args.train_ratio, train_frames=split,
        frames=len(files), hidden=hidden)), encoding='utf-8')
    print(f'{out}: {split} train frames, {removed}/{total} train people removed, {len(files) - split} test frames whole')


if __name__ == '__main__':
    main()
