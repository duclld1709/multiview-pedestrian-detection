#!/usr/bin/env python3
"""DESIGNED 60% annotation drops for Wildtrack that should hurt LESS than random.

Companion of make_missing_annotations.py (which builds the harmful MNAR drops). Same
contract: every strategy removes exactly round(0.6 * n) people from every train frame,
so strategies differ only in WHO is missing. Test frames are copied untouched.

Why random drop60 is not optimal for MVDeTr + BRL + YOLO pseudo labels
---------------------------------------------------------------------
A missing person is harmful because its BEV cell is trained as background. The repo has
two mechanisms that can neutralise that, and random drop wastes both of them:

1. YOLO pseudo evidence (frameDataset.get_pseudo_world_gt). A pseudo foot point and every
   blob cell within ``pseudo_suppress_radius_m`` = 1 m of an ANNOTATED person are deleted.
   So a dropped person standing within 1 m of a kept person gets no pseudo protection at
   all, however well YOLO sees them. Random drop cuts groups in half all the time.
2. The blob scales the negative loss by (1 - score * gauss): a dropped person whose YOLO
   foot points land on its cell costs (almost) nothing; one that YOLO misses is a full
   false negative.

The lesson from the MNAR runs is the constraint: easy_first (drop people seen by >= 5
cameras) collapsed to MODA 25.6 because n_views is a function of POSITION, so a whole BEV
region became "background". Any strategy here must keep the per-region drop rate at 60%.

Strategies (all per frame, exactly K = round(0.6 n) drops)
---------------------------------------------------------
random        uniform (reference; seeds are surveyed for the metric spread)
group         proximity groups (1 m single-linkage, the repo's suppression radius) are
              dropped or kept WHOLE -> no dropped person is ever within 1 m of a kept one,
              so its pseudo evidence survives. Choice among groups is random + region
              balance (whole-group drops alone make the per-region rate uneven).
rescue        group + region balance + prefer dropping the groups whose YOLO evidence
              covers their cells best ("annotate where the detector fails" - the active
              learning view of the 40% budget).
identity      every personID keeps ~40% of its appearances, evenly spaced in time
              (largest-deficit schedule): no identity / trajectory is left unlabelled for
              a long stretch. No pseudo information used.
hardkeep      region balance + drop the EASIEST people first (composite difficulty). Tests
              whether easy_first collapsed because of position (then this works) or
              because easy people must be labelled (then this fails too).

Region balance: a dual (Lagrange) price per 2 m x 2 m BEV tile is added to the priority
and adjusted until every tile is dropped at ~60% over the train split.

Usage
-----
  # survey: metrics of every strategy vs 20 random seeds, nothing written
  python scripts/make_strategic_drops.py --root data/Wildtrack \
      --pseudo-cache .../wildtrack_yolo26s.json --survey --random-seeds 20

  # write datasets (same layout as make_missing_annotations.py)
  python scripts/make_strategic_drops.py --root data/Wildtrack --pseudo-cache ... \
      --out data/Wildtrack_strategic --strategies group rescue identity hardkeep

  # apply FROZEN drop lists (exactly what was surveyed) instead of recomputing
  python scripts/make_strategic_drops.py --root ... --out ... --frozen drop_lists.json
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_missing_annotations as mma  # noqa: E402  (features + io helpers, single source)

# ---------------------------------------------------------------------------
# repo constants (MVDeTr defaults for Wildtrack)
# ---------------------------------------------------------------------------
WORLD_REDUCE = 4
CELL_M = 0.025 * WORLD_REDUCE                 # 0.1 m per reduced BEV cell
H_RED, W_RED = 480 // WORLD_REDUCE, 1440 // WORLD_REDUCE
SUPPRESS_CELLS = 1.0 / CELL_M                 # pseudo_suppress_radius_m = 1.0
SIGMA_CELLS = max(0.25 / CELL_M, 0.5)         # pseudo_sigma_m = 0.25
PATCH_R = max(int(np.ceil(3.0 * SIGMA_CELLS)), 1)
TILE_CELLS = 20                               # 2 m region tiles for balance / metrics
INTR = ['intr_CVLab1.xml', 'intr_CVLab2.xml', 'intr_CVLab3.xml', 'intr_CVLab4.xml',
        'intr_IDIAP1.xml', 'intr_IDIAP2.xml', 'intr_IDIAP3.xml']
EXTR = mma.WILDTRACK['extrinsic_files']

STRATEGIES = ['group', 'rescue', 'identity', 'hardkeep']


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_instances(root, train_ratio):
    meta = mma.WILDTRACK
    cam_centres = mma.camera_centres_cm(str(root), meta)
    raw, frames = {}, {}
    for src in sorted((root / 'annotations_positions').glob('*.json')):
        fr = int(src.stem)
        persons = json.load(src.open(encoding='utf-8'))
        raw[fr] = persons
        feats = mma.frame_features(persons, meta, cam_centres)
        for f in feats:
            # get_gt / get_pseudo_world_gt convention for ij indexing:
            # col = grid_y / reduce, row = grid_x / reduce (int truncation)
            f['row'] = int(f['grid_x'] / WORLD_REDUCE)
            f['col'] = int(f['grid_y'] / WORLD_REDUCE)
        frames[fr] = feats
    cutoff = int(meta['num_frame'] * train_ratio)
    train = sorted(f for f in frames if f < cutoff)
    return raw, frames, train, cutoff


def load_pseudo(cache_path, root, conf_thr, frames):
    """Per frame (P, 3) array of [row, col, score] pseudo foot points, repo maths verbatim."""
    import cv2
    proj = []
    for cam in range(7):
        fs = cv2.FileStorage(str(root / 'calibrations' / 'intrinsic_zero' / INTR[cam]),
                             cv2.FILE_STORAGE_READ)
        K = fs.getNode('camera_matrix').mat()
        fs.release()
        tree = ET.parse(str(root / 'calibrations' / 'extrinsic' / EXTR[cam])).getroot()
        rvec = np.array(tree.findall('rvec')[0].text.strip().split(' '), dtype=np.float32)
        tvec = np.array(tree.findall('tvec')[0].text.strip().split(' '), dtype=np.float32)
        R, _ = cv2.Rodrigues(rvec)
        Rt = np.hstack([R, np.array(tvec, dtype=np.float64).reshape(3, 1)])
        P = K @ Rt @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
        proj.append(np.linalg.inv(P))
    dets = json.load(open(cache_path))['detections']
    out = {}
    for fr in frames:
        pts = []
        for cam_key, boxes in dets.get(str(fr), {}).items():
            cam = int(cam_key)
            for b in boxes:
                x1, y1, x2, y2, s = map(float, b[:5])
                if s < conf_thr or x2 <= x1 or y2 <= y1:
                    continue
                w = proj[cam] @ np.array([(x1 + x2) * 0.5, y2, 1.0])
                wx, wy = w[0] / w[2], w[1] / w[2]
                gx, gy = int((wx + 300) / 2.5), int((wy + 900) / 2.5)
                row, col = int(gx // WORLD_REDUCE), int(gy // WORLD_REDUCE)
                if 0 <= row < H_RED and 0 <= col < W_RED:
                    pts.append((row, col, min(max(s, 0.0), 1.0)))
        out[fr] = np.array(pts, dtype=np.float64).reshape(-1, 3)
    return out


# ---------------------------------------------------------------------------
# effect of a drop on the loss: pseudo protection of every dropped person
# ---------------------------------------------------------------------------
def rescue_weights(rc, pseudo, kept_mask):
    """pseudo_weight at each person's GT cell given which people are kept (0 for kept).

    Replicates get_pseudo_world_gt: a pseudo point within 1 m of a kept GT is skipped, blob
    cells within 1 m of a kept GT are zeroed, weight = max(score * gauss) over points whose
    square patch (radius PATCH_R) reaches the cell. 1 = negative loss fully removed.
    """
    n = len(rc)
    w = np.zeros(n)
    if n == 0 or len(pseudo) == 0:
        return w
    kept = rc[kept_mask]
    pts = pseudo
    if len(kept):
        d2k = ((pts[:, None, :2] - kept[None]) ** 2).sum(-1).min(1)
        pts = pts[d2k > SUPPRESS_CELLS ** 2]
        if not len(pts):
            return w
    for i in np.where(~kept_mask)[0]:
        if len(kept) and ((kept - rc[i]) ** 2).sum(1).min() <= SUPPRESS_CELLS ** 2:
            continue
        dr, dc = pts[:, 0] - rc[i, 0], pts[:, 1] - rc[i, 1]
        inside = (np.abs(dr) <= PATCH_R) & (np.abs(dc) <= PATCH_R)
        if inside.any():
            g = np.exp(-(dr[inside] ** 2 + dc[inside] ** 2) / (2 * SIGMA_CELLS ** 2))
            w[i] = float((pts[inside, 2] * g).max())
    return w


def proximity_groups(rc):
    """1 m single-linkage components (same <= test as the repo's suppression)."""
    n = len(rc)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if ((rc[i] - rc[j]) ** 2).sum() <= SUPPRESS_CELLS ** 2:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def pick_exact(units, prio, K):
    """Choose units whose sizes sum to exactly K, maximising total priority (0/1 knapsack).

    Returns the chosen unit indices, or None if no exact subset exists.
    """
    NEG = -1e18
    layers = [np.full(K + 1, NEG)]
    layers[0][0] = 0.0
    for u, members in enumerate(units):
        prev, s, p = layers[-1], len(members), prio[u]
        cur = prev.copy()
        for k in range(K, s - 1, -1):
            if prev[k - s] > NEG and prev[k - s] + p > cur[k]:
                cur[k] = prev[k - s] + p
        layers.append(cur)
    if layers[-1][K] <= NEG:
        return None
    # cur[k] is either prev[k] (skip u) or a strict improvement prev[k-s]+p (take u)
    chosen, k = [], K
    for u in range(len(units) - 1, -1, -1):
        if layers[u + 1][k] != layers[u][k]:
            chosen.append(u)
            k -= len(units[u])
    assert k == 0 and sum(len(units[u]) for u in chosen) == K
    return chosen


# ---------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------
def frame_rng(seed, frame, name):
    return np.random.default_rng(np.random.SeedSequence([seed, frame, zlib.crc32(name.encode())]))


def tile_of(f):
    return (f['row'] // TILE_CELLS, f['col'] // TILE_CELLS)


def difficulty(frames, train):
    """Composite difficulty z-score (few views, occluded, small) from train statistics."""
    allf = [f for fr in train for f in frames[fr]]
    stats = {k: (np.mean([f[k] for f in allf]), np.std([f[k] for f in allf]) + 1e-9)
             for k in ('n_views', 'occ_ioa', 'max_bbox_h')}

    def z(f, k):
        return (f[k] - stats[k][0]) / stats[k][1]
    return {(fr, i): (-z(f, 'n_views') + z(f, 'occ_ioa') - z(f, 'max_bbox_h')) / 3.0
            for fr in train for i, f in enumerate(frames[fr])}


def select_frame(feats, K, base_prio, rng, use_groups, tile_price):
    """Pick K people to drop in one frame. base_prio: per-person 'drop me' score."""
    n = len(feats)
    if K == 0:
        return np.zeros(n, bool), 0
    rc = np.array([[f['row'], f['col']] for f in feats], dtype=np.float64)
    prio = np.array(base_prio, dtype=np.float64) + 1e-6 * rng.random(n)  # random tie-break
    if tile_price is not None:
        prio = prio + np.array([tile_price.get(tile_of(f), 0.0) for f in feats])
    units = proximity_groups(rc) if use_groups else [[i] for i in range(n)]
    uprio = [float(prio[m].sum()) for m in units]
    chosen = pick_exact(units, uprio, K)
    split = 0
    if chosen is None:  # no exact subset of whole groups: split the best leftover group
        units = [[i] for i in range(n)]
        chosen = pick_exact(units, list(prio), K)
        split = 1
    drop = np.zeros(n, bool)
    for u in chosen:
        drop[units[u]] = True
    return drop, split


def run_strategy(name, frames, train, ratio, seed, pseudo, diff, balance_iters=40, verbose=False):
    """Returns {frame: bool drop mask over frames[frame]} for the train split."""
    Ks = {fr: int(round(len(frames[fr]) * ratio)) for fr in train}

    if name == 'random':
        out = {}
        for fr in train:
            rng = frame_rng(seed, fr, name)
            m = np.zeros(len(frames[fr]), bool)
            m[rng.choice(len(frames[fr]), Ks[fr], replace=False)] = True
            out[fr] = m
        return out, dict(split_frames=0)

    if name == 'identity':
        # largest-deficit schedule in time order: deficit = ratio * seen - dropped
        seen, dropped, out = {}, {}, {}
        for fr in train:
            feats = frames[fr]
            rng = frame_rng(seed, fr, name)
            pids = [f['personID'] for f in feats]
            for p in pids:
                seen[p] = seen.get(p, 0) + 1
            deficit = np.array([ratio * seen[p] - dropped.get(p, 0) for p in pids])
            order = np.lexsort((rng.random(len(pids)), -deficit))
            m = np.zeros(len(feats), bool)
            m[order[:Ks[fr]]] = True
            for i in np.where(m)[0]:
                dropped[pids[i]] = dropped.get(pids[i], 0) + 1
            out[fr] = m
        return out, dict(split_frames=0)

    use_groups = name in ('group', 'rescue')
    balanced = name in ('group', 'rescue', 'hardkeep')

    def base_prio(fr):
        feats = frames[fr]
        if name == 'group':
            return frame_rng(seed, fr, name).random(len(feats))
        if name == 'hardkeep':
            return np.array([-diff[(fr, i)] for i in range(len(feats))])  # easy -> dropped first
        # rescue: pseudo weight each person would get if dropped with its whole group
        rc = np.array([[f['row'], f['col']] for f in feats], dtype=np.float64)
        return rescue_weights(rc, pseudo[fr], np.zeros(len(feats), bool))

    prios = {fr: base_prio(fr) for fr in train}
    tiles = {}
    for fr in train:
        for f in frames[fr]:
            tiles.setdefault(tile_of(f), 0)
            tiles[tile_of(f)] += 1
    price = {t: 0.0 for t in tiles} if balanced else None
    scale = float(np.std(np.concatenate([prios[fr] for fr in train]))) or 1.0
    iters = balance_iters if balanced else 1
    for it in range(iters):
        out, split = {}, 0
        for fr in train:
            rng = frame_rng(seed, fr, name)
            out[fr], s = select_frame(frames[fr], Ks[fr], prios[fr], rng, use_groups, price)
            split += s
        if not balanced:
            break
        rate = tile_drop_rates(frames, train, out)
        step = 2.0 * scale * (1.0 - it / iters)
        for t, (r, n) in rate.items():
            price[t] += step * (ratio - r)
        if verbose:
            dev = np.array([abs(r - ratio) for r, n in rate.values() if n >= 30])
            print(f'  [{name}] balance iter {it:2d}: max |tile rate - {ratio}| = {dev.max():.3f}, '
                  f'mean {dev.mean():.3f}')
    return out, dict(split_frames=split)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def tile_drop_rates(frames, train, masks):
    acc = {}
    for fr in train:
        for f, d in zip(frames[fr], masks[fr]):
            a = acc.setdefault(tile_of(f), [0, 0])
            a[0] += int(d)
            a[1] += 1
    return {t: (a[0] / a[1], a[1]) for t, a in acc.items()}


def metrics(frames, train, masks, pseudo, ratio, diff):
    n_drop = 0
    conflict = 0
    w_drop = []
    for fr in train:
        feats, m = frames[fr], masks[fr]
        rc = np.array([[f['row'], f['col']] for f in feats], dtype=np.float64).reshape(-1, 2)
        n_drop += int(m.sum())
        kept = rc[~m]
        for i in np.where(m)[0]:
            if len(kept) and ((kept - rc[i]) ** 2).sum(1).min() <= SUPPRESS_CELLS ** 2:
                conflict += 1
        if pseudo is not None:
            w_drop.extend(rescue_weights(rc, pseudo[fr], ~m)[m].tolist())
    out = dict(n_dropped=n_drop, conflict_pct=100.0 * conflict / n_drop)
    if pseudo is not None:
        w = np.array(w_drop)
        out['rescue_mean'] = float(w.mean())
        out['rescued_pct'] = float(100 * (w >= 0.5).mean())
        out['unprotected_fn'] = float((1 - w).sum())

    rate = tile_drop_rates(frames, train, masks)
    big = [(r, n) for r, n in rate.values() if n >= 30]
    rs, ns = np.array([r for r, _ in big]), np.array([n for _, n in big])
    out['tile_rate_std'] = float(np.sqrt(np.average((rs - ratio) ** 2, weights=ns)))
    out['tile_rate_maxdev'] = float(np.abs(rs - ratio).max())

    # per identity: drop-rate spread and longest unlabelled run (in annotated frames)
    seq = {}
    for fr in train:
        for f, d in zip(frames[fr], masks[fr]):
            seq.setdefault(f['personID'], []).append(int(d))
    rates, runs, long_runs, tot = [], [], 0, 0
    for p, s in seq.items():
        if len(s) < 10:
            continue
        rates.append(np.mean(s))
        best = cur = 0
        for d in s:
            cur = cur + 1 if d else 0
            best = max(best, cur)
            if cur >= 5:
                long_runs += 1
        tot += len(s)
        runs.append(best)
    out['id_rate_std'] = float(np.std(rates))
    out['id_max_run_mean'] = float(np.mean(runs))
    out['pct_in_run5plus'] = float(100 * long_runs / tot)

    # feature bias: standardised mean difference dropped - all
    allf = [f for fr in train for f in frames[fr]]
    dropf = [f for fr in train for f, d in zip(frames[fr], masks[fr]) if d]
    for k in ('n_views', 'occ_ioa', 'max_bbox_h'):
        a = np.array([f[k] for f in allf], dtype=float)
        b = np.array([f[k] for f in dropf], dtype=float)
        out[f'smd_{k}'] = float((b.mean() - a.mean()) / a.std())
    dv = np.array([diff[(fr, i)] for fr in train for i, d in enumerate(masks[fr]) if d])
    out['dropped_difficulty'] = float(dv.mean())
    return out


METRIC_ORDER = ['conflict_pct', 'rescue_mean', 'rescued_pct', 'unprotected_fn',
                'tile_rate_std', 'tile_rate_maxdev', 'id_rate_std', 'id_max_run_mean',
                'pct_in_run5plus', 'smd_n_views', 'smd_occ_ioa', 'smd_max_bbox_h',
                'dropped_difficulty']


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def drop_lists(frames, masks):
    return {str(fr): sorted(int(f['positionID']) for f, d in zip(frames[fr], masks[fr]) if d)
            for fr in sorted(masks)}


def fingerprint(lists):
    blob = json.dumps(lists, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(blob).hexdigest()


def write_dataset(out, name, raw, frames, train, masks, extra_stats):
    root = out / name
    obs, hid = root / 'annotations_positions', root / 'hidden_annotations_positions'
    obs.mkdir(parents=True, exist_ok=True)
    hid.mkdir(parents=True, exist_ok=True)
    rows, per_frame = [], []
    for fr in sorted(raw):
        persons = raw[fr]
        m = masks.get(fr, np.zeros(len(persons), bool))
        assert len(m) == len(persons)
        mma.save_json(obs / f'{fr:08d}.json', [p for p, d in zip(persons, m) if not d])
        mma.save_json(hid / f'{fr:08d}.json', [p for p, d in zip(persons, m) if d])
        split = 'train' if fr in masks else 'test'
        per_frame.append(dict(frame_id=fr, split=split, n_full=len(persons),
                              n_observed=int((~m).sum()), n_hidden=int(m.sum())))
        for f, d in zip(frames[fr], m):
            rows.append(dict(frame_id=fr, split=split, dropped=int(d),
                             **{k: f[k] for k in ('personID', 'positionID', 'grid_x', 'grid_y',
                                                  'n_views', 'occ_ioa', 'max_bbox_h',
                                                  'n_neighbors_2m', 'min_cam_dist_m')}))
    mma.write_csv(root / 'per_instance.csv', rows)
    mma.write_csv(root / 'per_frame_stats.csv', per_frame)
    json.dump(extra_stats, (root / 'stats.json').open('w'), indent=2)


def masks_from_lists(frames, lists):
    masks = {}
    for fr_s, pos in lists.items():
        fr = int(fr_s)
        pos = set(pos)
        m = np.array([f['positionID'] in pos for f in frames[fr]], bool)
        assert int(m.sum()) == len(pos), f'frame {fr}: frozen list names unknown positionIDs'
        masks[fr] = m
    return masks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--pseudo-cache', type=Path, help='YOLO cache (generate_pseudo_cache.py)')
    ap.add_argument('--pseudo-conf', type=float, default=0.5)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--ratio', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--train-ratio', type=float, default=0.9)
    ap.add_argument('--strategies', nargs='+', default=STRATEGIES, choices=STRATEGIES + ['random'])
    ap.add_argument('--survey', action='store_true', help='print metrics, also for random seeds')
    ap.add_argument('--random-seeds', type=int, default=20)
    ap.add_argument('--frozen', type=Path, help='json {strategy: {"sha256", "lists"}} to apply')
    ap.add_argument('--save-lists', type=Path, help='write the computed drop lists here')
    ap.add_argument('--free-per-frame', action='store_true',
                    help='frozen rule-driven sets: only the train TOTAL must equal the drop60 quota')
    a = ap.parse_args()

    root = a.root.expanduser().resolve()
    raw, frames, train, cutoff = load_instances(root, a.train_ratio)
    n_train = sum(len(frames[f]) for f in train)
    print(f'{len(train)} train frames, {n_train} train instances, cutoff frame {cutoff}')
    pseudo = load_pseudo(a.pseudo_cache, root, a.pseudo_conf, train) if a.pseudo_cache else None
    if pseudo is not None:
        print(f'pseudo foot points (conf >= {a.pseudo_conf}): '
              f'{sum(len(v) for v in pseudo.values())} in train frames')
    diff = difficulty(frames, train)

    results, all_masks, info = {}, {}, {}
    if a.frozen:
        frozen = json.load(a.frozen.open())
        for name, blob in frozen.items():
            assert fingerprint(blob['lists']) == blob['sha256'], f'{name}: sha256 mismatch'
            all_masks[name] = masks_from_lists(frames, blob['lists'])
            assert sorted(all_masks[name]) == train, f'{name}: frozen frames != train frames'
            info[name] = dict(source='frozen', sha256=blob['sha256'])
    else:
        for name in a.strategies:
            m, i = run_strategy(name, frames, train, a.ratio, a.seed, pseudo, diff,
                                verbose=a.survey)
            all_masks[name], info[name] = m, i

    quota = {fr: int(round(len(frames[fr]) * a.ratio)) for fr in train}
    for name, m in all_masks.items():
        if a.free_per_frame:  # rule-driven sets: same TOTAL as random drop60, per-frame rate free
            assert int(sum(m[fr].sum() for fr in train)) == sum(quota.values()), name
        else:
            for fr in train:  # identical quota contract with make_missing_annotations
                assert int(m[fr].sum()) == quota[fr], (name, fr)
        results[name] = metrics(frames, train, m, pseudo, a.ratio, diff)
        results[name].update(info[name])
        results[name]['sha256'] = fingerprint(drop_lists(frames, m))

    rnd = None
    if a.survey:
        rs = []
        for s in range(1, a.random_seeds + 1):
            m, _ = run_strategy('random', frames, train, a.ratio, s, pseudo, diff)
            rs.append(metrics(frames, train, m, pseudo, a.ratio, diff))
        keys = [k for k in METRIC_ORDER if k in rs[0]]
        rnd = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in keys}
        print(f'\n{"metric":20s} {"random (mean+-sd, " + str(a.random_seeds) + " seeds)":>30s} '
              + ' '.join(f'{n:>11s}' for n in results))
        for k in keys:
            line = f'{k:20s} {rnd[k][0]:18.3f} +- {rnd[k][1]:7.3f}  '
            for n in results:
                v = results[n][k]
                z = (v - rnd[k][0]) / rnd[k][1] if rnd[k][1] > 0 else 0.0
                line += f' {v:7.3f}({z:+5.1f}z)'[:12].rjust(12)
            print(line)
        for n in results:
            print(f'{n:10s} sha256 {results[n]["sha256"][:16]}  split_frames {results[n].get("split_frames")}')

    if a.save_lists:
        blob = {n: dict(sha256=results[n]['sha256'], lists=drop_lists(frames, m))
                for n, m in all_masks.items()}
        json.dump(blob, a.save_lists.open('w'), separators=(',', ':'))
        print('saved drop lists ->', a.save_lists)

    if a.out:
        out = a.out.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        for name, m in all_masks.items():
            stats = dict(strategy=name, ratio=a.ratio, seed=a.seed, train_cutoff_frame_id=cutoff,
                         train_instances_full=n_train,
                         train_instances_hidden=int(sum(m[f].sum() for f in train)),
                         train_instances_observed=int(n_train - sum(m[f].sum() for f in train)),
                         global_drop_ratio=float(sum(m[f].sum() for f in train) / n_train),
                         metrics=results[name], random_reference=rnd)
            write_dataset(out, name, raw, frames, train, m, stats)
            print(f'[{name}] written -> {out / name}')
        test_rows = [dict(frame_id=fr, **{k: f[k] for k in ('grid_x', 'grid_y', 'personID', 'n_views',
                                                           'occ_ioa', 'max_bbox_h', 'n_neighbors_2m',
                                                           'min_cam_dist_m')})
                     for fr in sorted(frames) if fr >= cutoff for f in frames[fr]]
        mma.write_csv(out / 'test_difficulty.csv', test_rows)
        json.dump(dict(strategies=results, random_reference=rnd), (out / 'summary.json').open('w'),
                  indent=2)
        # test frames must be untouched
        for name in all_masks:
            for fr in sorted(frames):
                if fr >= cutoff:
                    w = json.load((out / name / 'annotations_positions' / f'{fr:08d}.json').open())
                    assert w == raw[fr], f'{name}: test frame {fr} modified'
        print('OK: test frames identical to source in every strategy')
    return 0


if __name__ == '__main__':
    sys.exit(main())
