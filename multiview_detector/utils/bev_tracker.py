"""Causal BEV tracker: post-processing on top of `heatmap.decode`, using past frames only.

Every peak >= `high` is output exactly as `decode(heat, grid, high)` would output it, so the tracker only ADDS people,
and only inside the ROI (people outside it are left exactly as the plain decode gives them):
  * hysteresis: a peak in [low, high) inside the ROI is output when it continues a confirmed track (it cannot start one);
  * coasting:   a confirmed track that finds no peak keeps being output at its predicted position for up to `coast`
                seconds (e.g. a person merged into a neighbour's blob), unless the spot is already taken by an output
                closer than `min_sep`, lies within `edge` of the ROI border, or the heat there is below `support`.
Every setting is in seconds or metres, not frames, so settings tuned on 1 Hz labelled frames behave the same during
video playback at 10-30 FPS: a track is confirmed once it has been matched for `confirm` seconds, and the velocity
used to predict decays with a `half_life` (0 = predict no motion).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .heatmap import decode


@dataclass
class Track:
    xy: np.ndarray
    born: float
    seen: float          # time of the last matched peak
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def confirmed(self, confirm):
        return self.seen - self.born >= confirm


@dataclass
class BevTracker:
    grid: object
    high: float = 0.4
    low: float = 0.2
    coast: float = 5.0
    support: float = 0.1
    half_life: float = 1.0
    gate: float = 1.0      # metres a person may move between two updates
    confirm: float = 0.5   # seconds a track must have been matched before it may coast or accept weak peaks
    smooth: float = 0.25   # velocity smoothing time constant, seconds
    min_sep: float = 0.4
    edge: float = 0.3
    roi: object = None     # anything with x0, y0, x1, y1
    min_dist: float = 0.3
    nms_kernel: int = 5
    max_det: int = 40
    max_gap: float = 1.5   # a longer jump (or going back in time) resets the tracker
    tracks: list = field(default_factory=list)
    last_t: float = None

    def reset(self):
        self.tracks, self.last_t = [], None

    def _drift(self, dt):
        """Distance travelled per unit of velocity over dt, and the velocity factor left after it."""
        if self.half_life <= 0 or dt <= 0:
            return 0.0, 1.0 if dt <= 0 else 0.0
        decay = 0.5 ** (dt / self.half_life)
        return self.half_life / math.log(2) * (1 - decay), decay

    def __call__(self, heat, t, peaks=None):
        """heat: (rows, cols) probabilities (numpy or tensor); t: seconds. Returns [(X, Y, score, kind)] with kind
        'strong' (a plain detection), 'weak' (hysteresis) or 'coast'. `peaks` may pass decode(heat, grid, <= low)."""
        if self.last_t is None or t < self.last_t or t - self.last_t > self.max_gap:
            self.reset()
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        heat = heat.cpu().numpy() if hasattr(heat, 'cpu') else np.asarray(heat)
        if peaks is None:
            import torch
            peaks = decode(torch.from_numpy(heat), self.grid, self.low, self.nms_kernel, self.max_det, self.min_dist)
        peaks = [p for p in peaks if p[2] >= self.low]
        drift, decay = self._drift(dt)
        predicted = [tr.xy + tr.velocity * drift for tr in self.tracks]

        pairs = sorted((float(np.hypot(*(predicted[i] - p[:2]))), i, j)
                       for i in range(len(self.tracks)) for j, p in enumerate(peaks))
        track_of, used = {}, set()
        for dist, i, j in pairs:
            if dist <= self.gate and i not in used and j not in track_of:
                used.add(i)
                track_of[j] = i

        out, kept = [], []
        alpha = 1 - math.exp(-dt / self.smooth) if self.smooth > 0 else 1.0
        for j, (X, Y, s) in enumerate(peaks):
            xy = np.array([X, Y])
            i = track_of.get(j)
            if i is not None:
                tr = self.tracks[i]
                confirmed = tr.confirmed(self.confirm)
                if dt > 0:
                    tr.velocity = alpha * (xy - tr.xy) / dt + (1 - alpha) * tr.velocity
                tr.xy, tr.seen = xy, t
                kept.append(tr)
                if s >= self.high:
                    out.append((X, Y, s, 'strong'))
                elif confirmed and self._inside(xy):
                    out.append((X, Y, s, 'weak'))
            elif s >= self.high:
                kept.append(Track(xy, t, t))
                out.append((X, Y, s, 'strong'))

        rows, cols = heat.shape
        for i, tr in enumerate(self.tracks):
            if i in used or t - tr.seen > self.coast:
                continue
            xy = predicted[i]
            tr.xy, tr.velocity = xy, tr.velocity * decay
            kept.append(tr)
            if not tr.confirmed(self.confirm) or self._near_edge(xy):
                continue
            if any(np.hypot(xy[0] - o[0], xy[1] - o[1]) < self.min_sep for o in out):
                continue
            r, c = np.round(self.grid.to_rc(xy)[0]).astype(int)
            h = float(heat[min(max(r, 0), rows - 1), min(max(c, 0), cols - 1)])
            if h >= self.support:
                out.append((float(xy[0]), float(xy[1]), h, 'coast'))
        self.tracks = kept
        return out

    def _inside(self, xy):
        r = self.roi
        return r is None or (r.x0 <= xy[0] <= r.x1 and r.y0 <= xy[1] <= r.y1)

    def _near_edge(self, xy):
        if self.roi is None:
            return False
        r = self.roi
        return not (r.x0 + self.edge <= xy[0] <= r.x1 - self.edge and r.y0 + self.edge <= xy[1] <= r.y1 - self.edge)
