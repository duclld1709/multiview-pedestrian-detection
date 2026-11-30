#!/usr/bin/env python3
"""Simulate STRUCTURED (non-random) missing annotations for Wildtrack.

`test_copy.py` drops annotations uniformly at random inside each train frame -- an MAR
(missing-at-random) assumption. Real annotation is not like that: annotators label the
EASY people (close to a camera, unoccluded, seen by many cameras) and miss the HARD
ones. That is MNAR. This script builds one dataset per MNAR mechanism, all at the SAME
drop ratio, so the only variable left is *which* people are missing.

Two-tier drop, per frame, with quota K = round(n_persons * ratio):

  1. criterion tier -- the planned population C (e.g. ``n_views <= 4``)
       |C| <= K  ->  drop all of C, short by K - |C|
       |C| >  K  ->  drop only the K hardest of C; the rest of C is KEPT and counted
                     as `criterion_truncated`
  2. top-up tier   -- drop K - |C| more from outside C, so the quota is met exactly.
                      --topup random (default) = genuinely unplanned, keeps the
                      criterion tier interpretable; --topup rank = continue down the
                      difficulty ranking.

Both tier sizes are reported in stats.json and printed, because a criterion that only
covers 40% of a 60% quota means 20% of the drops are NOT what the experiment claims to
study.

Output layout mirrors test_copy.py so the notebook can wire it straight into the
repo's own hook (``--drop_ratio <name>`` reads
``<dataset_root>/drop_annotations/<name>/annotations_positions``):

    <out>/<pattern>/annotations_positions/         <- what the model trains on
    <out>/<pattern>/hidden_annotations_positions/  <- what was taken away
    <out>/<pattern>/stats.json
    <out>/<pattern>/per_frame_stats.csv
    <out>/<pattern>/per_instance.csv               <- features + tier, for visualisation
    <out>/test_difficulty.csv                      <- test-split features, for stratified eval
    <out>/summary.json

TEST frames are copied byte-identical: every pattern is evaluated against the same
fully annotated ground truth.

Example:
    python scripts/make_missing_annotations.py \
        --root data/Wildtrack --out data/Wildtrack_missing --ratio 0.6 --seed 1
"""

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# dataset constants (Wildtrack); kept explicit instead of importing the repo so
# this script runs anywhere, including before the training repo is cloned.
# ---------------------------------------------------------------------------
WILDTRACK = dict(
    num_frame=2000,
    num_cam=7,
    grid_shape=(480, 1440),      # N_row (grid_x / i), N_col (grid_y / j)
    pos_mod=480,                 # positionID -> grid_x = pos % 480, grid_y = pos // 480
    grid_cell_cm=2.5,
    origin_cm=(-300.0, -900.0),  # world_cm = grid * 2.5 + origin
    extrinsic_files=['extr_CVLab1.xml', 'extr_CVLab2.xml', 'extr_CVLab3.xml', 'extr_CVLab4.xml',
                     'extr_IDIAP1.xml', 'extr_IDIAP2.xml', 'extr_IDIAP3.xml'],
)

# Criterion thresholds are the TRAIN-SPLIT MEDIANS of the full Wildtrack annotations,
# measured once and frozen here so every run is byte-reproducible. The script prints the
# medians it actually measures so a mismatch is impossible to miss.
#
#   feature     : per-instance difficulty signal
#   harder      : 'low' = a LOW value means hard;  'high' = a HIGH value means hard
#   criterion   : (op, threshold) defining the planned population
PATTERNS = {
    'few_views':  dict(feature='n_views',    harder='low',  criterion=('<=', 4),
                       desc='seen by at most 4 of 7 cameras'),
    'occluded':   dict(feature='occ_ioa',    harder='high', criterion=('>=', 0.25),
                       desc='at least 25% of the body covered by someone in front (train median)'),
    'small_bbox': dict(feature='max_bbox_h', harder='low',  criterion=('<=', 417),
                       desc='largest box at most 417 px tall (far from every camera)'),
    'easy_first': dict(feature='n_views',    harder='high', criterion=('>=', 5),
                       desc='MIRROR CONTROL: seen by at least 5 cameras (drops the EASY half)'),
}

FEATURES = ['n_views', 'occ_ioa', 'max_bbox_h', 'n_neighbors_2m']


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def camera_centres_cm(root, meta):
    """World-coordinate camera centres in cm, from the extrinsic calibration.

    OpenCV stores rvec/tvec; the centre is -R^T t. Needed to tell whether an
    overlapping person is actually IN FRONT of the target (real occlusion) or behind it
    (harmless overlap in the image).
    """
    import cv2
    centres = []
    for fname in meta['extrinsic_files']:
        fpath = os.path.join(root, 'calibrations', 'extrinsic', fname)
        tree = ET.parse(fpath)
        rvec = np.array([float(v) for v in tree.find('rvec').text.split()], dtype=np.float64)
        tvec = np.array([float(v) for v in tree.find('tvec').text.split()], dtype=np.float64)
        R = cv2.Rodrigues(rvec)[0]
        centres.append((-R.T @ tvec).reshape(3))
    return np.stack(centres)


def grid_from_pos(pos, meta):
    return pos % meta['pos_mod'], pos // meta['pos_mod']


def world_cm_from_grid(gx, gy, meta):
    ox, oy = meta['origin_cm']
    return gx * meta['grid_cell_cm'] + ox, gy * meta['grid_cell_cm'] + oy


def is_visible(view):
    """Same emptiness test as frameDataset.prepare_gt: all four coords == -1."""
    return not (view['xmin'] == -1 and view['xmax'] == -1
                and view['ymin'] == -1 and view['ymax'] == -1)


# ---------------------------------------------------------------------------
# per-instance difficulty features
# ---------------------------------------------------------------------------
def frame_features(persons, meta, cam_centres):
    """Difficulty features for every person in one frame.

    occ_ioa: for each visible view, the largest fraction of this person's box covered by
    another person's box, counting ONLY people closer to that camera; then averaged over
    the visible views. Depth-filtering is what makes this occlusion rather than mere
    overlap -- a person standing behind the target hides nothing.
    """
    n = len(persons)
    gxy = np.array([grid_from_pos(p['positionID'], meta) for p in persons], dtype=np.float64).reshape(n, 2)
    world = np.stack([world_cm_from_grid(gxy[i, 0], gxy[i, 1], meta) for i in range(n)]) if n else \
        np.zeros((0, 2))
    # distance of every person to every camera, in cm (feet on the ground, z = 0)
    cam_dist = np.linalg.norm(
        np.concatenate([world, np.zeros((n, 1))], axis=1)[:, None, :] - cam_centres[None, :, :],
        axis=2) if n else np.zeros((0, len(cam_centres)))
    # ground-plane neighbour distance in metres
    if n:
        d = np.linalg.norm(gxy[:, None, :] - gxy[None, :, :], axis=2) * meta['grid_cell_cm'] / 100.0
    else:
        d = np.zeros((0, 0))

    out = []
    for i, p in enumerate(persons):
        vis = [c for c in range(meta['num_cam']) if is_visible(p['views'][c])]
        heights = [p['views'][c]['ymax'] - p['views'][c]['ymin'] for c in vis]
        occ_per_view = []
        for c in vis:
            v = p['views'][c]
            area = (v['xmax'] - v['xmin']) * (v['ymax'] - v['ymin'])
            if area <= 0:
                continue
            worst = 0.0
            for j, q in enumerate(persons):
                if j == i or not is_visible(q['views'][c]):
                    continue
                if cam_dist[j, c] >= cam_dist[i, c]:
                    continue  # behind the target in this view -> cannot occlude it
                w = q['views'][c]
                ix = max(0.0, min(v['xmax'], w['xmax']) - max(v['xmin'], w['xmin']))
                iy = max(0.0, min(v['ymax'], w['ymax']) - max(v['ymin'], w['ymin']))
                worst = max(worst, ix * iy / area)
            occ_per_view.append(min(worst, 1.0))
        out.append({
            'personID': int(p['personID']),
            'positionID': int(p['positionID']),
            'grid_x': int(gxy[i, 0]),
            'grid_y': int(gxy[i, 1]),
            'n_views': len(vis),
            'occ_ioa': float(np.mean(occ_per_view)) if occ_per_view else 1.0,
            'max_bbox_h': float(max(heights)) if heights else 0.0,
            'n_neighbors_2m': int(((d[i] > 0) & (d[i] < 2.0)).sum()) if n else 0,
            'min_cam_dist_m': float(cam_dist[i].min() / 100.0) if n else 0.0,
        })
    return out


def difficulty_score(feats, pattern):
    """Higher score = dropped earlier. Sign flips for 'low means hard' features."""
    vals = np.array([f[pattern['feature']] for f in feats], dtype=np.float64)
    return -vals if pattern['harder'] == 'low' else vals


def satisfies(feats, pattern):
    op, thr = pattern['criterion']
    vals = np.array([f[pattern['feature']] for f in feats], dtype=np.float64)
    return vals <= thr if op == '<=' else vals >= thr


# ---------------------------------------------------------------------------
# the drop itself
# ---------------------------------------------------------------------------
def select_drops(feats, pattern, ratio, rng, topup_mode):
    """Indices to drop in one frame, plus the tier each one belongs to.

    Returns (drop_idx, tier_of_idx, counters).
    """
    n = len(feats)
    K = int(round(n * ratio))
    K = max(0, min(K, n))
    counters = dict(quota=K, n_criterion=0, n_topup=0, n_criterion_truncated=0,
                    frame_short=0, frame_over=0)
    if n == 0 or K == 0:
        return [], {}, counters

    score = difficulty_score(feats, pattern)
    in_crit = satisfies(feats, pattern)
    # deterministic tie-break: annotation order must not decide who is dropped
    jitter = rng.permutation(n)
    order = np.lexsort((jitter, -score))  # hardest first

    crit_ranked = [i for i in order if in_crit[i]]
    rest_ranked = [i for i in order if not in_crit[i]]

    tier = {}
    if len(crit_ranked) >= K:
        drop = crit_ranked[:K]
        for i in drop:
            tier[i] = 'criterion'
        counters['n_criterion'] = K
        counters['n_criterion_truncated'] = len(crit_ranked) - K
        counters['frame_over'] = 1
    else:
        drop = list(crit_ranked)
        for i in drop:
            tier[i] = 'criterion'
        counters['n_criterion'] = len(crit_ranked)
        need = K - len(crit_ranked)
        if topup_mode == 'rank':
            extra = rest_ranked[:need]
        else:
            extra = rng.choice(np.array(rest_ranked), size=need, replace=False).tolist() \
                if need else []
        for i in extra:
            tier[int(i)] = 'topup'
        drop += [int(i) for i in extra]
        counters['n_topup'] = need
        counters['frame_short'] = 1
    return drop, tier, counters


def simulate(dataset, root, out, ratio, seed, train_ratio, patterns, topup_mode):
    if dataset != 'wildtrack':
        raise NotImplementedError(
            f'only wildtrack is implemented; {dataset} needs its own grid/unit constants '
            f'(pos_mod, origin_cm, extrinsic file names) before the occlusion and '
            f'neighbour maths can be trusted')
    meta = WILDTRACK
    ann_dir = root / 'annotations_positions'
    if not ann_dir.is_dir():
        raise FileNotFoundError(f'missing annotation directory: {ann_dir}')
    files = sorted(ann_dir.glob('*.json'))
    if not files:
        raise FileNotFoundError(f'no .json files in {ann_dir}')

    cam_centres = camera_centres_cm(str(root), meta)
    train_cutoff = int(meta['num_frame'] * train_ratio)

    # ---- pass 1: read every frame once, compute features -------------------
    raw, feats_by_frame = {}, {}
    for src in files:
        frame = int(src.stem)
        with src.open(encoding='utf-8') as f:
            persons = json.load(f)
        for i, p in enumerate(persons):
            if len(p['views']) != meta['num_cam']:
                raise ValueError(f'{src}: person[{i}] has {len(p["views"])} views, '
                                 f'expected {meta["num_cam"]}')
        raw[frame] = persons
        feats_by_frame[frame] = frame_features(persons, meta, cam_centres)

    train_frames = sorted(f for f in raw if f < train_cutoff)
    test_frames = sorted(f for f in raw if f >= train_cutoff)
    all_train = [f for fr in train_frames for f in feats_by_frame[fr]]
    n_train = len(all_train)
    quota_total = sum(int(round(len(raw[fr]) * ratio)) for fr in train_frames)

    print(f'{len(raw)} frames: {len(train_frames)} train ({n_train} instances), '
          f'{len(test_frames)} test ({sum(len(feats_by_frame[f]) for f in test_frames)} instances)')
    print(f'quota at ratio {ratio}: {quota_total} instances ({100 * quota_total / n_train:.2f}%)\n')
    print('train-split medians (cross-check against the frozen thresholds in PATTERNS):')
    for name in FEATURES:
        v = np.array([f[name] for f in all_train], dtype=np.float64)
        print(f'  {name:16s} median {np.median(v):8.3f}  p25 {np.percentile(v, 25):8.3f}  '
              f'p75 {np.percentile(v, 75):8.3f}')
    print()

    out.mkdir(parents=True, exist_ok=True)
    summary, drop_sets = {}, {}

    for pname in patterns:
        pattern = PATTERNS[pname]
        proot = out / pname
        obs_dir, hid_dir = proot / 'annotations_positions', proot / 'hidden_annotations_positions'
        obs_dir.mkdir(parents=True, exist_ok=True)
        hid_dir.mkdir(parents=True, exist_ok=True)

        agg = dict(quota=0, n_criterion=0, n_topup=0, n_criterion_truncated=0,
                   frames_short=0, frames_over=0)
        per_frame_rows, per_instance_rows, dropped_frames = [], [], {}

        for frame in sorted(raw):
            persons, feats = raw[frame], feats_by_frame[frame]
            is_train = frame < train_cutoff
            if is_train:
                # one RNG per (seed, pattern, frame): changing one pattern never shifts another
                # zlib.crc32, not hash(): str hashing is salted per process, which would
                # make the top-up selection differ between runs of this script
                rng = np.random.default_rng(np.random.SeedSequence(
                    [seed, frame, zlib.crc32(pname.encode())]))
                drop_idx, tier, c = select_drops(feats, pattern, ratio, rng, topup_mode)
                agg['quota'] += c['quota']
                agg['n_criterion'] += c['n_criterion']
                agg['n_topup'] += c['n_topup']
                agg['n_criterion_truncated'] += c['n_criterion_truncated']
                agg['frames_short'] += c['frame_short']
                agg['frames_over'] += c['frame_over']
            else:
                drop_idx, tier = [], {}

            drop_set = set(drop_idx)
            dropped_frames[frame] = sorted(feats[i]['positionID'] for i in drop_set)
            observed = [p for i, p in enumerate(persons) if i not in drop_set]
            hidden = [p for i, p in enumerate(persons) if i in drop_set]
            assert len(observed) + len(hidden) == len(persons)

            save_json(obs_dir / f'{frame:08d}.json', observed)
            save_json(hid_dir / f'{frame:08d}.json', hidden)

            per_frame_rows.append(dict(
                frame_id=frame, split='train' if is_train else 'test',
                n_full=len(persons), n_observed=len(observed), n_hidden=len(hidden),
                n_criterion=sum(1 for i in drop_set if tier.get(i) == 'criterion'),
                n_topup=sum(1 for i in drop_set if tier.get(i) == 'topup'),
                frame_drop_ratio=(len(hidden) / len(persons)) if persons else 0.0))
            for i, f in enumerate(feats):
                per_instance_rows.append(dict(
                    frame_id=frame, split='train' if is_train else 'test',
                    dropped=int(i in drop_set), tier=tier.get(i, 'kept'),
                    **{k: f[k] for k in ('personID', 'positionID', 'grid_x', 'grid_y',
                                         'n_views', 'occ_ioa', 'max_bbox_h',
                                         'n_neighbors_2m', 'min_cam_dist_m')}))

        n_dropped = sum(r['n_hidden'] for r in per_frame_rows if r['split'] == 'train')
        global_ratio = n_dropped / n_train if n_train else 0.0
        op, thr = pattern['criterion']
        covered = int(satisfies(all_train, pattern).sum())

        stats = dict(
            dataset=dataset, pattern=pname, seed=seed, ratio=ratio, topup_mode=topup_mode,
            criterion=f'{pattern["feature"]} {op} {thr}', criterion_desc=pattern['desc'],
            feature=pattern['feature'], harder=pattern['harder'],
            train_cutoff_frame_id=train_cutoff,
            num_train_frames=len(train_frames), num_test_frames=len(test_frames),
            train_instances_full=n_train,
            train_instances_observed=n_train - n_dropped,
            train_instances_hidden=n_dropped,
            quota_total=agg['quota'],
            criterion_population=covered,
            pct_criterion_population=100.0 * covered / n_train,
            n_criterion=agg['n_criterion'],
            n_topup=agg['n_topup'],
            pct_criterion_of_quota=100.0 * agg['n_criterion'] / max(agg['quota'], 1),
            pct_topup_of_quota=100.0 * agg['n_topup'] / max(agg['quota'], 1),
            n_criterion_truncated=agg['n_criterion_truncated'],
            frames_short_of_criterion=agg['frames_short'],
            frames_over_criterion=agg['frames_over'],
            global_drop_ratio=global_ratio,
            note=('criterion tier = the planned MNAR population; top-up tier = extra drops '
                  'OUTSIDE the plan, needed because the criterion does not fill the quota'),
        )
        summary[pname] = stats
        drop_sets[pname] = dropped_frames

        write_csv(proot / 'per_frame_stats.csv', per_frame_rows)
        write_csv(proot / 'per_instance.csv', per_instance_rows)
        with (proot / 'stats.json').open('w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        assert abs(global_ratio - ratio) < 0.01, \
            f'{pname}: global drop {global_ratio:.4f} is more than 1pp off the target {ratio}'
        print(f'[{pname:11s}] {pattern["feature"]} {op} {thr}  '
              f'covers {100 * covered / n_train:5.1f}% | '
              f'planned {agg["n_criterion"]:5d} ({stats["pct_criterion_of_quota"]:5.1f}% of quota) | '
              f'top-up {agg["n_topup"]:5d} ({stats["pct_topup_of_quota"]:5.1f}%) | '
              f'truncated {agg["n_criterion_truncated"]:4d} | '
              f'global {100 * global_ratio:.2f}%')

    # ---- cross-pattern guarantees -----------------------------------------
    verify_identical_quota(summary, drop_sets, patterns)
    verify_test_untouched(raw, out, patterns, test_frames)

    # ---- test-split difficulty, for stratified evaluation ------------------
    test_rows = [dict(frame_id=fr, **{k: f[k] for k in
                                      ('grid_x', 'grid_y', 'personID', 'n_views', 'occ_ioa',
                                       'max_bbox_h', 'n_neighbors_2m', 'min_cam_dist_m')})
                 for fr in test_frames for f in feats_by_frame[fr]]
    write_csv(out / 'test_difficulty.csv', test_rows)
    with (out / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f'\ntest_difficulty.csv: {len(test_rows)} test instances')
    print(f'saved to {out}')
    print(f'layout: <out>/<pattern>/annotations_positions/  ->  wire as '
          f'<dataset_root>/drop_annotations/<pattern>/annotations_positions')
    return summary


def verify_identical_quota(summary, drop_sets, patterns):
    """Every pattern must remove the same COUNT from the same FRAMES.

    This is what makes the comparison clean: the only difference between the datasets is
    which people are gone, never how many or from where.
    """
    ref = patterns[0]
    ref_counts = {fr: len(v) for fr, v in drop_sets[ref].items()}
    for p in patterns[1:]:
        counts = {fr: len(v) for fr, v in drop_sets[p].items()}
        if counts != ref_counts:
            bad = [fr for fr in ref_counts if ref_counts[fr] != counts.get(fr)]
            raise AssertionError(f'{p} drops a different count than {ref} in frames {bad[:5]}')
        if summary[p]['train_instances_hidden'] != summary[ref]['train_instances_hidden']:
            raise AssertionError(f'{p} total differs from {ref}')
    print(f'\nOK: all {len(patterns)} patterns drop {summary[ref]["train_instances_hidden"]} '
          f'instances from the same frames -- only WHO differs')


def verify_test_untouched(raw, out, patterns, test_frames):
    for p in patterns:
        for fr in test_frames:
            written = json.load((out / p / 'annotations_positions' / f'{fr:08d}.json').open())
            if written != raw[fr]:
                raise AssertionError(f'{p}: test frame {fr} was modified')
            hidden = json.load((out / p / 'hidden_annotations_positions' / f'{fr:08d}.json').open())
            if hidden:
                raise AssertionError(f'{p}: test frame {fr} has {len(hidden)} hidden entries')
    print(f'OK: all {len(test_frames)} test frames identical to the source in every pattern')


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='wildtrack', choices=['wildtrack'])
    p.add_argument('--root', required=True, type=Path,
                   help='dataset root containing annotations_positions/ and calibrations/')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--ratio', type=float, default=0.6, help='per-frame drop ratio')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--train-ratio', type=float, default=0.9,
                   help="must match frameDataset's train_ratio (0.9)")
    p.add_argument('--patterns', nargs='+', default=list(PATTERNS),
                   choices=list(PATTERNS))
    p.add_argument('--topup', default='random', choices=['random', 'rank'],
                   help="how to fill the quota when the criterion runs out; 'random' keeps "
                        "the criterion tier interpretable, 'rank' continues down the "
                        'difficulty ranking')
    a = p.parse_args()
    simulate(a.dataset, a.root.expanduser().resolve(), a.out.expanduser().resolve(),
             a.ratio, a.seed, a.train_ratio, a.patterns, a.topup)


if __name__ == '__main__':
    sys.exit(main())
