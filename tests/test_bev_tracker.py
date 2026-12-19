import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiview_detector.utils.bev_tracker import BevTracker
from multiview_detector.utils.heatmap import decode
from multiview_detector.utils.projection import BevGrid

GRID = BevGrid(0, 0, 6, 5, 0.05)
ROI = SimpleNamespace(x0=0, y0=0, x1=6, y1=5)


def heat(*people):
    """Gaussian blobs (sigma 0.2 m) at (X, Y, peak)."""
    X, Y = GRID.centers()
    h = np.zeros(X.shape, np.float32)
    for x, y, peak in people:
        h = np.maximum(h, peak * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * 0.2 ** 2)))
    return h


def kinds(out):
    return sorted(kind for *_, kind in out)


class BevTrackerTest(unittest.TestCase):
    def test_keeps_plain_detections(self):
        tracker = BevTracker(GRID, roi=ROI)
        for t in range(5):
            h = heat((2, 2, .9), (4, 3, .5), (3, 1.5, .3))
            plain = decode(torch.from_numpy(h), GRID, .4)
            strong = [d[:3] for d in tracker(h, float(t)) if d[3] == 'strong']
            self.assertEqual(sorted(strong), sorted(plain))

    def test_weak_peak_needs_a_confirmed_track(self):
        tracker = BevTracker(GRID, roi=ROI)
        self.assertEqual(tracker(heat((2, 2, .3)), 0.0), [])  # weak and new: not output
        tracker = BevTracker(GRID, roi=ROI)
        tracker(heat((2, 2, .9)), 0.0)
        tracker(heat((2, 2, .9)), 1.0)
        self.assertEqual(kinds(tracker(heat((2, 2, .3)), 2.0)), ['weak'])

    def test_adds_nobody_outside_the_roi(self):
        tracker = BevTracker(GRID, roi=SimpleNamespace(x0=0, y0=0, x1=3, y1=5), support=0.0)
        for t in range(3):
            tracker(heat((3.3, 2, .9), (1, 2, .9)), float(t))  # one person just outside the ROI, one inside
        self.assertEqual(kinds(tracker(heat((3.3, 2, .3), (1, 2, .3)), 3.0)), ['weak'])  # weak peak: inside only
        out = tracker(heat(), 4.0)                                                       # both vanish: inside coasts
        self.assertEqual([(round(x, 1), kind) for x, _, _, kind in out], [(1.0, 'coast')])

    def test_coasts_through_a_merge_then_drops(self):
        tracker = BevTracker(GRID, roi=ROI, coast=3.0, support=0.0)
        for t in range(3):
            tracker(heat((2, 2, .9), (2.6, 2, .9)), float(t))
        merged = heat((2.6, 2, .9))
        self.assertEqual(kinds(tracker(merged, 3.0)), ['coast', 'strong'])
        self.assertEqual(kinds(tracker(merged, 5.0 - 0.5)), ['coast', 'strong'])
        for t in (5.0, 6.0, 7.0):
            out = tracker(merged, t)
        self.assertEqual(kinds(out), ['strong'])

    def test_frame_rate_independent(self):
        """A person who vanishes coasts for the same time at 1 Hz and at 10 Hz."""
        def coasted(rate):
            tracker = BevTracker(GRID, roi=ROI, coast=2.0, support=0.0)
            n = 0
            for k in range(int(6 * rate)):
                t = k / rate
                out = tracker(heat((2, 2, .9)) if t < 2 else heat(), t)
                n += t >= 2 and any(kind == 'coast' for *_, kind in out)
            return n / rate
        self.assertAlmostEqual(coasted(1), coasted(10), delta=1.0)

    def test_resets_on_a_jump(self):
        tracker = BevTracker(GRID, roi=ROI, support=0.0)
        for t in range(3):
            tracker(heat((2, 2, .9)), float(t))
        self.assertEqual(tracker(heat(), 10.0), [])  # seek forward: no ghost from before
        self.assertEqual(tracker.tracks, [])


if __name__ == '__main__':
    unittest.main()
