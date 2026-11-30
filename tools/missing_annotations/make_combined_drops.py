#!/usr/bin/env python3
"""Combined removal sets for WILDTRACK: unlabelled frames + per-instance removal in the other frames.

Train split = the first 360 annotated frames (90%), test = the last 40 (never touched).

  unlabelled frames  72 of the 360 train frames (20%), drawn uniformly at random (seed 2026), the SAME
                     frames for every set. ALL their labels are removed and NO annotation file is
                     written: a missing file means "unlabelled" (unknown), never "empty". With
                     --unlabelled_frames off the detectors skip these frames; with it on they get only
                     the frame-level pseudo loss. (An empty [] file would train them as all-background.)
  labelled frames    the other 288 train frames: each loses exactly round(r * n) of its n pedestrians,
                     chosen by the `rescue` strategy of make_strategic_drops.py.

Sets: frame20_rescue20 (r = 0.2), frame20_rescue60 (r = 0.6). The lists used in the report are frozen in
data_splits/drop_lists_combined_v1.json (SHA-256 checked on load).

Output (--out DATA_ROOT) is a dataset root that MVDetBRL and MVDeTrBRL read directly:
  DATA_ROOT/Image_subsets, calibrations, rectangles.pom, annotations_positions  -> symlinks to --root
  DATA_ROOT/drop_annotations/<set>/annotations_positions          training labels of the set
  DATA_ROOT/drop_annotations/<set>/hidden_annotations_positions   removed labels (never read in training)
  DATA_ROOT/drop_annotations/<set>/{per_instance.csv, per_frame_stats.csv, stats.json}
  DATA_ROOT/drop_annotations/{summary.json, test_difficulty.csv}
annotations_positions at the root stays the COMPLETE label set: the test ground truth (gt.txt) is built
from it, so every MODA is measured against full labels.

Usage
-----
  # apply the frozen lists (what the report used)
  python tools/missing_annotations/make_combined_drops.py --root /path/to/Wildtrack \\
      --pseudo-cache pseudo_cache/wildtrack_yolo26s.json \\
      --frozen data_splits/drop_lists_combined_v1.json --out /path/to/Wildtrack_combined

  # recompute the lists from scratch (not needed to reproduce the report)
  python tools/missing_annotations/make_combined_drops.py --root ... --pseudo-cache ... --save-lists new.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_missing_annotations as mma  # noqa: E402
import make_strategic_drops as msd  # noqa: E402

SETS = {'frame20_rescue20': 0.2, 'frame20_rescue60': 0.6}
ROOT_LINKS = ['Image_subsets', 'calibrations', 'rectangles.pom', 'annotations_positions']


def build(frames, labelled, unlabelled, ratio, seed, pseudo, diff):
    masks, info = msd.run_strategy('rescue', frames, labelled, ratio, seed, pseudo, diff)
    for fr in unlabelled:
        masks[fr] = np.ones(len(frames[fr]), bool)
    return masks, info


def link_root(out, src):
    """Symlink the images, calibrations and complete labels of the source dataset into out/."""
    for entry in ROOT_LINKS:
        s, d = src / entry, out / entry
        if not s.exists():
            raise FileNotFoundError(f'{s} missing from the source dataset')
        if d.is_symlink():
            d.unlink()
        elif d.exists():
            raise FileExistsError(f'{d} exists and is not a symlink; refusing to overwrite')
        d.symlink_to(s.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, type=Path, help='original WILDTRACK root (complete labels)')
    ap.add_argument('--pseudo-cache', type=Path, required=True, help='YOLO cache (generate_pseudo_cache.py)')
    ap.add_argument('--pseudo-conf', type=float, default=0.5)
    ap.add_argument('--labelled-frac', type=float, default=0.8, help='fraction of TRAIN frames that keep labels')
    ap.add_argument('--seed', type=int, default=1, help='rescue tie-break seed')
    ap.add_argument('--unlabelled-seed', type=int, default=2026, help='seed of the random unlabelled frames')
    ap.add_argument('--train-ratio', type=float, default=0.9)
    ap.add_argument('--frozen', type=Path, help='apply these frozen lists instead of recomputing')
    ap.add_argument('--save-lists', type=Path)
    ap.add_argument('--out', type=Path, help='dataset root to write (see the docstring)')
    a = ap.parse_args()

    root = a.root.expanduser().resolve()
    raw, frames, train, cutoff = msd.load_instances(root, a.train_ratio)
    n_unl = len(train) - int(round(len(train) * a.labelled_frac))
    if a.frozen:
        frozen = json.load(a.frozen.open())
        unl_sets = {tuple(b['unlabelled_frames']) for b in frozen.values()}
        assert len(unl_sets) == 1, 'every set must share the same unlabelled frames'
        unlabelled = sorted(unl_sets.pop())
    else:
        rng = np.random.default_rng(a.unlabelled_seed)
        unlabelled = sorted(int(f) for f in rng.choice(train, n_unl, replace=False))
    assert len(unlabelled) == n_unl and set(unlabelled) <= set(train)
    labelled = [f for f in train if f not in set(unlabelled)]
    n_inst = {k: sum(len(frames[f]) for f in v) for k, v in
              dict(train=train, labelled=labelled, unlabelled=unlabelled).items()}
    print(f'{len(train)} train frames: {len(labelled)} labelled, {len(unlabelled)} unlabelled; instances {n_inst}')
    pseudo = msd.load_pseudo(a.pseudo_cache, root, a.pseudo_conf, train)
    diff = msd.difficulty(frames, labelled)

    masks, info = {}, {}
    if a.frozen:
        assert sorted(frozen) == sorted(SETS), sorted(frozen)
        for name, blob in frozen.items():
            assert msd.fingerprint(blob['lists']) == blob['sha256'], f'{name}: sha256 mismatch'
            masks[name] = msd.masks_from_lists(frames, blob['lists'])
            assert sorted(masks[name]) == train, f'{name}: frozen frames != train frames'
            info[name] = dict(source='frozen')
    else:
        for name, r in SETS.items():
            masks[name], info[name] = build(frames, labelled, unlabelled, r, a.seed, pseudo, diff)

    results = {}
    for name, m in masks.items():
        r = SETS[name]
        for fr in labelled:      # exact per-frame quota in the labelled frames
            assert int(m[fr].sum()) == int(round(len(frames[fr]) * r)), (name, fr)
        for fr in unlabelled:    # nothing left in the unlabelled frames
            assert bool(m[fr].all()), (name, fr)
        res = msd.metrics(frames, labelled, {f: m[f] for f in labelled}, pseudo, r, diff)
        res.update(info[name])
        hid_lab = int(sum(m[f].sum() for f in labelled))
        res.update(ratio_labelled_frames=r, labelled_frames=len(labelled), unlabelled_frames=len(unlabelled),
                   unlabelled_frame_ids=unlabelled, hidden_in_labelled_frames=hid_lab,
                   kept=n_inst['labelled'] - hid_lab, hidden_in_unlabelled_frames=n_inst['unlabelled'],
                   sha256=msd.fingerprint(msd.drop_lists(frames, m)))
        results[name] = res
        print(f'[{name}] kept {res["kept"]} / {n_inst["train"]} train labels '
              f'({100 * res["kept"] / n_inst["train"]:.1f}%) | sha256 {res["sha256"][:16]}')

    if a.save_lists:
        a.save_lists.parent.mkdir(parents=True, exist_ok=True)
        blob = {n: dict(sha256=results[n]['sha256'], unlabelled_frames=unlabelled,
                        lists=msd.drop_lists(frames, m)) for n, m in masks.items()}
        json.dump(blob, a.save_lists.open('w'), separators=(',', ':'))
        print('saved drop lists ->', a.save_lists)

    if a.out:
        out = a.out.expanduser().resolve()
        drops = out / 'drop_annotations'
        drops.mkdir(parents=True, exist_ok=True)
        link_root(out, root)
        for name, m in masks.items():
            hidden = int(sum(m[f].sum() for f in train))
            stats = dict(set=name, ratio_labelled_frames=SETS[name], labelled_frac=a.labelled_frac,
                         seed=a.seed, train_cutoff_frame_id=cutoff, unlabelled_frame_ids=unlabelled,
                         train_instances_full=n_inst['train'], train_instances_hidden=hidden,
                         train_instances_observed=n_inst['train'] - hidden,
                         global_drop_ratio=hidden / n_inst['train'], metrics=results[name])
            msd.write_dataset(drops, name, raw, frames, train, m, stats)
            for fr in unlabelled:   # unlabelled, not empty: remove the (empty) observed file
                (drops / name / 'annotations_positions' / f'{fr:08d}.json').unlink()
            print(f'[{name}] written -> {drops / name}')
        test_rows = [dict(frame_id=fr, **{k: f[k] for k in ('grid_x', 'grid_y', 'personID', 'n_views',
                                                           'occ_ioa', 'max_bbox_h', 'n_neighbors_2m',
                                                           'min_cam_dist_m')})
                     for fr in sorted(frames) if fr >= cutoff for f in frames[fr]]
        mma.write_csv(drops / 'test_difficulty.csv', test_rows)
        json.dump(dict(sets=results), (drops / 'summary.json').open('w'), indent=2)
        for name in masks:
            ann = drops / name / 'annotations_positions'
            for fr in sorted(frames):
                if fr >= cutoff:
                    assert json.load((ann / f'{fr:08d}.json').open()) == raw[fr], f'{name}: test frame {fr} modified'
                elif fr in set(unlabelled):
                    assert not (ann / f'{fr:08d}.json').exists(), f'{name}: unlabelled frame {fr} has a file'
                    h = json.load((drops / name / 'hidden_annotations_positions' / f'{fr:08d}.json').open())
                    assert h == raw[fr], f'{name}: hidden copy of unlabelled frame {fr} incomplete'
            assert len(list(ann.glob('*.json'))) == len(raw) - len(unlabelled), name
        print(f'OK: test frames untouched, unlabelled frames have no annotation file. Data root: {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
