"""WaveTrack labels: chronological split, simulated missing annotations, BEV / per-view / pseudo targets."""
import json

import numpy as np

from multiview_detector.utils.heatmap import gaussian_target


def load_people(rec):
    """{frame: [person dict]} from annotations_positions/*.json (positionID + per-view boxes)."""
    people = {}
    for path in sorted(rec.labels.glob('*.json')):
        if path.stem.isdigit():
            with path.open(encoding='utf-8') as stream:
                people[int(path.stem)] = json.load(stream)
    return people


def ground_points(people, roi):
    """Metric (X, Y) of each person: an explicit metric position when the label has one (WaveTrackNew's
    reviewed labels store `position_m` with positionID None), otherwise positionID on the ROI grid."""
    points = []
    for person in people:
        metric = person.get('position_m', person.get('ground_m'))
        if metric is not None:
            if len(metric) != 2 or not np.all(np.isfinite(np.asarray(metric, dtype=float))):
                raise ValueError(f'invalid position_m {metric}')
            points.append((float(metric[0]), float(metric[1])))
            continue
        position = person.get('positionID')
        rows, cols = roi.shape
        if type(position) is not int or not 0 <= position < rows * cols:
            raise ValueError(f'invalid positionID {position}')
        row, col = divmod(position, cols)
        offset = 0 if roi.node_positions else 0.5
        points.append((roi.x0 + (col + offset) * roi.cell, roi.y0 + (row + offset) * roi.cell))
    return points


def chronological_split(frames, train_ratio):
    """First floor(ratio * n) labelled frames (in time) train, the rest test."""
    frames = sorted(frames)
    cut = int(np.floor(len(frames) * train_ratio + 1e-9))
    return frames[:cut], frames[cut:]


def drop_instances(people, ratio, frame, seed=1):
    """data_tools/simulate_dropped_annotations.py split_instances_by_ratio (instance mode): the same
    per-frame RNG stream, so frame f keeps the same people in every model's run."""
    n = len(people)
    n_drop = max(0, min(int(round(n * ratio)), n))
    if n == 0 or ratio <= 0 or n_drop == 0:
        return list(people), []
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame, int(round(ratio * 1000))]))
    dropped = set(rng.choice(n, size=n_drop, replace=False).tolist())
    return ([p for i, p in enumerate(people) if i not in dropped],
            [p for i, p in enumerate(people) if i in dropped])


# ---------------------------------------------------------------------------------------------------------
# Robustness protocols (report Sections V.2.2.2 and V.2.2.3)
# ---------------------------------------------------------------------------------------------------------
# random      drop_instances above (main protocol; the seed includes the ratio, so 45 % and 60 % drop
#             unrelated people)
# nested      one permutation per (seed, frame), independent of the ratio: the people dropped at 45 % are
#             a subset of those dropped at 60 %, so a difference between ratios measures HOW MANY labels are
#             missing, not WHICH ones
# few_views / occluded / small_bbox   non-random: a priority set of hard people is dropped first (hardest
#             first), the quota is topped up at random when the set is smaller than it
# group       1 m proximity groups (single linkage) dropped whole, in random order
DROP_MODES = ('random', 'nested', 'group', 'few_views', 'occluded', 'small_bbox')
# feature, and which end of it is hard. WILDTRACK's frozen criteria (o >= 0.25, h_max <= 417 px, <= 4 of 7
# views) are its TRAIN-SPLIT MEDIANS; the same rule is re-measured on the dataset at hand (mnar_thresholds).
MNAR = {
    'few_views': dict(feature='n_views', harder='low'),
    'occluded': dict(feature='occ_ioa', harder='high'),
    'small_bbox': dict(feature='max_bbox_h', harder='low'),
}
GROUP_LINK_M = 1.0


def quota(n, ratio):
    return max(0, min(int(round(n * ratio)), n))


def _split(people, hidden):
    return [p for i, p in enumerate(people) if i not in hidden], [p for i, p in enumerate(people) if i in hidden]


def drop_nested(people, ratio, frame, seed=1):
    order = np.random.default_rng(np.random.SeedSequence([seed, frame])).permutation(len(people))
    return _split(people, set(order[:quota(len(people), ratio)].tolist()))


def visible_boxes(person, cameras):
    """{camera index: [xmin, ymin, xmax, ymax]} of the views where the person is annotated."""
    boxes = {}
    for view in person.get('views', []):
        k = cameras.get((view.get('camera') or f"Cam{int(view['viewNum']) + 1}").lower())
        box = [float(view[key]) for key in ('xmin', 'ymin', 'xmax', 'ymax')]
        if k is not None and not all(v == -1 for v in box):
            boxes[k] = box
    return boxes


def person_features(people, points, cams):
    """Per-person difficulty of report V.2.2.3, from the complete labels of one frame.

    n_views     cameras in which the person is annotated
    occ_ioa     per visible view, the largest fraction of the person's box covered by the box of someone
                CLOSER to that camera (a person behind hides nothing); mean over the visible views
    max_bbox_h  largest box height over the visible views (small even in the most favourable view)
    """
    cameras = {c.name.lower(): k for k, c in enumerate(cams)}
    boxes = [visible_boxes(p, cameras) for p in people]
    feet = np.column_stack([np.asarray(points, float).reshape(-1, 2), np.zeros(len(points))])
    dist = np.linalg.norm(feet[:, None] - np.array([c.center for c in cams])[None], axis=2)  # (n, cams)
    features = []
    for i, own in enumerate(boxes):
        occlusion = []
        for k, (x0, y0, x1, y1) in own.items():
            area = (x1 - x0) * (y1 - y0)
            if area <= 0:
                continue
            worst = 0.0
            for j, other in enumerate(boxes):
                if j == i or k not in other or dist[j, k] >= dist[i, k]:
                    continue
                u0, v0, u1, v1 = other[k]
                worst = max(worst, max(0., min(x1, u1) - max(x0, u0)) * max(0., min(y1, v1) - max(y0, v0)) / area)
            occlusion.append(min(worst, 1.0))
        features.append(dict(n_views=len(own), occ_ioa=float(np.mean(occlusion)) if occlusion else 1.0,
                             max_bbox_h=max((b[3] - b[1] for b in own.values()), default=0.0)))
    return features


def mnar_thresholds(features_by_frame):
    values = lambda key: [f[key] for frame in features_by_frame for f in frame]  # noqa: E731
    return {spec['feature']: float(np.median(values(spec['feature']))) for spec in MNAR.values()}


def drop_mnar(people, features, ratio, frame, seed, pattern, threshold):
    """Two tiers: the priority set (feature at or beyond the threshold) hardest first, then a random top-up.
    Returns kept, hidden and how many of the hidden came from the priority set."""
    n, k = len(people), quota(len(people), ratio)
    spec = MNAR[pattern]
    values = np.array([f[spec['feature']] for f in features], float)
    low = spec['harder'] == 'low'
    priority = values <= threshold if low else values >= threshold
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame, int(round(ratio * 1000))]))
    order = np.lexsort((rng.permutation(n), values if low else -values))  # hardest first, random tie-break
    hidden = [int(i) for i in order if priority[i]][:k]
    rest = [i for i in range(n) if not priority[i]]
    n_priority = len(hidden)
    if k > n_priority:
        hidden += rng.choice(rest, size=k - n_priority, replace=False).tolist()
    return (*_split(people, set(hidden)), n_priority)


def proximity_groups(points, link_m=GROUP_LINK_M):
    """Connected components of 'at most link_m apart' on the ground plane (single linkage)."""
    xy = np.asarray(points, float).reshape(-1, 2)
    parent = list(range(len(xy)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            if np.hypot(*(xy[i] - xy[j])) <= link_m:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(xy)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def fill_group_quota(groups, k):
    """Indices to hide: whole groups taken in the given (random) order until exactly k people are hidden.

    Every group that still fits the remaining quota is taken whole; a group too large is skipped, not a stop.
    Only if the quota is still short after one pass is ONE skipped group split (its first members), so the
    quota stays exact and as few kept people as possible stand within 1 m of a hidden one.

    groups  list of index lists, already shuffled; sizes sum to n >= k
    returns (hidden indices, number of groups that had to be split to hit k exactly)
    """
    hidden, skipped = [], []
    for group in groups:
        if len(hidden) + len(group) <= k:
            hidden += group
        else:
            skipped.append(group)
    need = k - len(hidden)
    if need == 0:
        return hidden, 0
    # every skipped group is larger than `need` (it did not fit when less was hidden), so one split suffices
    return hidden + skipped[0][:need], 1


def drop_groups(people, points, ratio, frame, seed=1):
    groups = proximity_groups(points)
    order = np.random.default_rng(np.random.SeedSequence([seed, frame, int(round(ratio * 1000))])).permutation(len(groups))
    hidden, n_split = fill_group_quota([groups[i] for i in order], quota(len(people), ratio))
    return (*_split(people, set(hidden)), n_split)


def exclude_frames(frames, percent, seed=2026):
    """Per-frame removal (report V.2.2.2): percent % of the train frames, drawn once with a fixed seed, are
    excluded from training entirely (no labels, no pseudo labels). Returns (kept frames, excluded frames)."""
    n_out = int(round(len(frames) * percent / 100))
    out = set(np.random.default_rng(seed).choice(len(frames), size=n_out, replace=False).tolist()) if n_out else set()
    return [f for i, f in enumerate(frames) if i not in out], [f for i, f in enumerate(frames) if i in out]


def simulate_missing(people, frames, ratio, mode, seed, roi, cams):
    """{frame: kept people} for the train frames, and stats for the log / split.json."""
    if mode not in DROP_MODES:
        raise ValueError(f'unknown drop mode {mode}')
    kept, stats = {}, dict(mode=mode, total=0, hidden=0)
    points = {f: ground_points(people[f], roi) for f in frames} if mode != 'random' else {}
    if mode in MNAR:
        features = {f: person_features(people[f], points[f], cams) for f in frames}
        stats['thresholds'] = thresholds = mnar_thresholds(features.values())
        stats['from_priority_set'] = 0
    if mode == 'group':
        stats['groups_split'] = 0
    for f in frames:
        if mode == 'random':
            kept[f], hidden = drop_instances(people[f], ratio, f, seed)
        elif mode == 'nested':
            kept[f], hidden = drop_nested(people[f], ratio, f, seed)
        elif mode == 'group':
            kept[f], hidden, n_split = drop_groups(people[f], points[f], ratio, f, seed)
            stats['groups_split'] += n_split
        else:
            feature = MNAR[mode]['feature']
            kept[f], hidden, n_priority = drop_mnar(people[f], features[f], ratio, f, seed, mode, thresholds[feature])
            stats['from_priority_set'] += n_priority
        stats['total'] += len(people[f])
        stats['hidden'] += len(hidden)
    return kept, stats


def view_annotations(rec, people_by_frame, frames, kind):
    """Per-view supervision tensors (F, N, 2, P, 2), normalised image coords, NaN padded.

    kind 'mvdet':  head / foot points (bbox top-centre and bottom-centre, clipped to the image).
    kind 'mvdetr': bbox corners (xmin, ymin) / (xmax, ymax), unclipped.
    viewNum k is camera Cam{k+1}, matched by name with the calibration.
    """
    cameras = {c.name.lower(): k for k, c in enumerate(rec.cams)}
    max_people = max([1] + [len(people_by_frame[f]) for f in frames])
    result = np.full((len(frames), len(rec.cams), 2, max_people, 2), np.nan, np.float32)
    for i, frame in enumerate(frames):
        for j, person in enumerate(people_by_frame[frame]):
            for view in person.get('views', []):
                k = cameras.get((view.get('camera') or f"Cam{int(view['viewNum']) + 1}").lower())
                if k is None:
                    continue
                box = np.array([view[key] for key in ('xmin', 'ymin', 'xmax', 'ymax')], dtype=float)
                if np.all(box == -1):
                    continue
                if not np.isfinite(box).all() or box[2] < box[0] or box[3] < box[1]:
                    raise ValueError(f'{frame}: invalid per-view bounding box {box}')
                width, height = rec.cams[k].image_size
                if kind == 'mvdet':
                    u = np.clip((box[0] + box[2]) / 2, 0, width - 1)
                    v = np.clip(box[[1, 3]], 0, height - 1)
                    result[i, k, :, j, 0] = 2 * u / (width - 1) - 1
                    result[i, k, :, j, 1] = 2 * v / (height - 1) - 1
                else:
                    result[i, k, :, j] = 2 * box.reshape(2, 2) / np.array([width - 1, height - 1]) - 1
    return result


def load_pseudo_cache(path):
    with open(path, encoding='utf-8') as stream:
        data = json.load(stream)
    detections = data.get('detections', {})
    if not isinstance(detections, dict):
        raise ValueError(f'{path}: expected {{"detections": {{frame: {{camera: [[x1, y1, x2, y2, score]]}}}}}}')
    return detections


def pseudo_target(grid, cams, frame_detections, gt_points, sigma_cells, conf_threshold=0.5,
                  suppress_radius_m=0.0):
    """frameDataset.get_pseudo_world_gt on a metric grid: every confident box's bottom-centre is
    projected to the floor with its camera's calibration and drawn as its own Gaussian blob
    (peak 1, same sigma as the model's BEV target); the confidence map is blob * score. Blobs within
    `suppress_radius_m` of a kept GT position are removed (0 m: only the GT's own cell)."""
    rows, cols = grid.shape
    heat = np.zeros((rows, cols), np.float32)
    weight = np.zeros((rows, cols), np.float32)
    gt_rc = np.round(grid.to_rc(gt_points)).astype(int) if len(gt_points) else np.zeros((0, 2), int)
    suppress = suppress_radius_m / grid.cell
    radius = int(3 * sigma_cells)
    for cam_key, boxes in (frame_detections or {}).items():
        k = int(cam_key)
        if not 0 <= k < len(cams):
            continue
        feet, scores = [], []
        for detection in boxes:
            x1, y1, x2, y2, score = map(float, detection[:5])
            if score < conf_threshold or not np.isfinite([x1, y1, x2, y2, score]).all() or x2 <= x1 or y2 <= y1:
                continue
            feet.append(((x1 + x2) / 2, y2))
            scores.append(min(max(score, 0.0), 1.0))
        if not feet:
            continue
        XY = cams[k].image_to_ground(np.array(feet))
        for (X, Y), score in zip(XY, scores):
            if not np.isfinite([X, Y]).all():
                continue
            r, c = np.round(grid.to_rc([(X, Y)])[0]).astype(int)
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            if len(gt_rc) and np.min(((gt_rc - (r, c)) ** 2).sum(1)) <= suppress ** 2:
                continue
            r0, r1, c0, c1 = max(0, r - radius), min(rows, r + radius + 1), max(0, c - radius), min(cols, c + radius + 1)
            rr, cc = np.mgrid[r0:r1, c0:c1]
            patch = np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * sigma_cells ** 2)).astype(np.float32)
            if len(gt_rc):
                near = np.min((gt_rc[:, 0, None, None] - rr) ** 2 + (gt_rc[:, 1, None, None] - cc) ** 2, 0) <= suppress ** 2
                patch = np.where(near, 0.0, patch)
            np.maximum(heat[r0:r1, c0:c1], patch, out=heat[r0:r1, c0:c1])
            np.maximum(weight[r0:r1, c0:c1], patch * score, out=weight[r0:r1, c0:c1])
    return heat, weight


def bev_target(grid, points, sigma_cells):
    return gaussian_target(grid, points, sigma_cells) if points else np.zeros(grid.shape, np.float32)
