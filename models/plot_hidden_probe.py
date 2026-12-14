"""Plot, per epoch, the fraction of REMOVED train people whose BEV prediction exceeds tau_conf.

Reads the hidden_probe.npz that MVDet / MVDeTr main.py write into their logdir (models/hidden_probe.py).

    python models/plot_hidden_probe.py --title "MVDet, WaveTrack drop 60%" \
        --run "Loss gốc=models/MVDet/logs/.../hidden_probe.npz" \
        --run "AABL=models/MVDet/logs/.../hidden_probe.npz" \
        --out results/hidden_probe/mvdet_drop60.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


# dataviz reference palette (categorical slots 1-2, light surface), validated: CVD dE 26.6
SERIES = ['#257de0', '#f47230']
MARKERS = ['o', 's']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'


def hidden_above_tau(q, y, tau_conf, tau_pos):
    """Summary of one epoch. q: prediction at each removed person's BEV cell; y: the target there built
    from the KEPT labels (> 0 when a kept neighbour's Gaussian reaches it). Returns a dict of plain
    numbers with at least 'frac' (0-1), the value plotted; other keys go to the CSV."""
    # TODO(human)


def load(spec):
    label, path = spec.split('=', 1)
    data = np.load(path)
    tau_conf, tau_pos = float(data['tau_conf']), float(data['tau_pos'])
    rows = [hidden_above_tau(q, data['y'], tau_conf, tau_pos) for q in data['q']]
    return label, tau_conf, np.array([r['frac'] for r in rows]) * 100, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='"label=path/to/run.probe.npz", repeatable')
    ap.add_argument('--out', required=True, help='PNG path; a .csv table and a .pdf are written beside it')
    ap.add_argument('--title', default='MVDet, WaveTrack drop 60%')
    args = ap.parse_args()

    runs = [load(spec) for spec in args.run]
    if len(runs) > len(SERIES):
        raise ValueError(f'at most {len(SERIES)} runs')
    taus = {tau for _, tau, _, _ in runs}
    if len(taus) != 1:
        raise ValueError(f'runs use different tau_conf {taus}: not comparable on one axis')
    tau = taus.pop()

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2})
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    top = max(float(y.max()) for _, _, y, _ in runs)
    for i, (label, _, y, _) in enumerate(runs):
        epochs = np.arange(1, len(y) + 1)
        ax.plot(epochs, y, color=SERIES[i], lw=2, marker=MARKERS[i], ms=4, markevery=5,
                markeredgecolor='white', markeredgewidth=1, label=label)
        ax.annotate(f'{label}  {y[-1]:.1f}%', (epochs[-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(f'% người bị xóa có q ≥ τ_conf = {tau:g}')
    ax.set_ylim(0, max(5, top * 1.12))
    ax.set_xlim(1, max(len(y) for _, _, y, _ in runs))
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper left', labelcolor=INK2)
    ax.set_title(f'{args.title}: người bị xóa nhãn có q ≥ τ_conf', loc='left', color=INK, fontsize=11)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
    with out.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        keys = sorted(runs[0][3][0])
        writer.writerow(['run', 'epoch', *keys])
        for label, _, _, rows in runs:
            for ep, row in enumerate(rows, 1):
                writer.writerow([label, ep, *(row[k] for k in keys)])
    print(f'-> {out}, {out.with_suffix(".pdf").name}, {out.with_suffix(".csv").name}')


if __name__ == '__main__':
    main()
