"""Per-epoch probe of the people removed from the train labels (drop_annotations/drop_XX/hidden.json).

After every epoch, main.py runs the model on the train frames (no augmentation) and records, at the
reduced BEV cell of every removed person:
  q  the prediction the BEV loss thresholds (MVDet: raw map; MVDeTr: sigmoid heatmap),
  y  the training target there, built from the KEPT labels only (> 0 when a kept neighbour reaches it).
AABL calls a background cell (y < tau_pos) "ambiguous" when q >= tau_conf. One <logdir>/hidden_probe.npz
holds q per epoch, y, and the thresholds, so the plot can apply any counting rule afterwards.
"""
import json
import os

import numpy as np
import torch


class HiddenProbe:
    def __init__(self, base, anno_dir, reduce, tau_pos, tau_conf, logdir):
        path = os.path.join(os.path.dirname(anno_dir), 'hidden.json')
        with open(path, encoding='utf-8') as f:
            meta = json.load(f)
        self.cells = {}
        for frame, pids in meta['hidden'].items():
            xy = np.array([base.get_worldgrid_from_pos(pid) for pid in pids]).reshape(-1, 2)
            # same cell as the training target: xy indexing, int(coord / reduce) -> (row, col)
            self.cells[int(frame)] = np.stack([(xy[:, 1] / reduce).astype(int), (xy[:, 0] / reduce).astype(int)], 1)
        self.n = sum(len(c) for c in self.cells.values())
        self.tau_pos, self.tau_conf = float(tau_pos), float(tau_conf)
        self.out = os.path.join(logdir, 'hidden_probe.npz')
        self.q, self.y, self.order = [], None, None
        print(f'hidden probe: {self.n} removed people on {len(self.cells)} train frames, '
              f'tau_pos {self.tau_pos}, tau_conf {self.tau_conf}')

    @torch.no_grad()
    def run(self, epoch, batches):
        """batches yields (frames, q, y): frame ids and (B, H, W) maps of prediction and target."""
        qs, ys, order = [], [], []
        for frames, q, y in batches:
            for k, frame in enumerate(np.atleast_1d(np.asarray(frames))):
                rc = self.cells.get(int(frame))
                if rc is None or not len(rc):
                    continue
                r = np.clip(rc[:, 0], 0, q.shape[-2] - 1)
                c = np.clip(rc[:, 1], 0, q.shape[-1] - 1)
                qs.append(q[k][r, c].float().cpu().numpy())
                ys.append(y[k][r, c].float().cpu().numpy())
                order.append(int(frame))
        q, y = np.concatenate(qs), np.concatenate(ys)
        if len(q) != self.n:
            raise ValueError(f'probe saw {len(q)} removed people, expected {self.n}')
        if self.order is None:
            self.order, self.y = order, y
        elif order != self.order:
            raise ValueError('probe frame order changed between epochs')
        self.q.append(q)
        np.savez_compressed(self.out, q=np.stack(self.q), y=self.y, frames=np.array(self.order),
                            tau_pos=self.tau_pos, tau_conf=self.tau_conf)
        bg = y < self.tau_pos
        print(f'hidden probe epoch {epoch}: q >= tau_conf for {(q >= self.tau_conf).mean() * 100:.1f}% of all '
              f'{len(q)} removed people, {(q[bg] >= self.tau_conf).mean() * 100:.1f}% of the {bg.sum()} '
              f'outside kept Gaussians (y < tau_pos); median q {np.median(q):.3f}')
