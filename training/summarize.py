"""Table of finished runs in runs/wavetrack (final-epoch test metrics) plus measured inference speed.

    python -m training.summarize [--speed runs/wavetrack/speed.json] [--markdown runs/wavetrack/RESULTS.md]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'wavetrack'))
    ap.add_argument('--speed', default=None, help='JSON written by training.benchmark_speed --out')
    ap.add_argument('--markdown', default=None)
    args = ap.parse_args()
    speed = json.loads(Path(args.speed).read_text())['models'] if args.speed else {}
    rows = []
    for path in sorted(Path(args.runs).glob('*.run.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        name = path.name[:-len('.run.json')]
        cfg = run['config']
        test = run.get('final_test')
        mode = cfg.get('drop_mode', 'random')
        setting = ('full' if cfg['drop_ratio'] == 0 else f'drop{cfg["drop_ratio"]}' +
                   ('' if mode == 'random' else f' {mode}') + (f' s{cfg["drop_seed"]}' if cfg['drop_seed'] != 1 else ''))
        if cfg.get('exclude_frames'):
            setting = f'-{cfg["exclude_frames"]}% frames, {setting}'
        setting += (' +AABL' if cfg['aabl'] else '') + (' +PL' if cfg['pseudo_cache'] else '')
        s = speed.get(f'{name}.pt') or {}
        rows.append([name, run['architecture'], setting, f'{run["train_frames"]}/{run["test_frames"]}',
                     f'{run["params_m"]:.2f}',
                     *(f'{test[k] * 100:.1f}' if test else '-' for k in ('MODA', 'MODP', 'precision', 'recall')),
                     f'{test["err_cm_mean"]:.1f}' if test else '-',
                     f'{s["median_ms"]:.1f}' if s else '-', f'{s["fps"]:.1f}' if s else '-',
                     f'{run["minutes"]:.0f}'])
    header = ['run', 'arch', 'setting', 'train/test', 'params M', 'MODA', 'MODP', 'P', 'R', 'err cm',
              'infer ms', 'fps', 'train min']
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    text = '\n'.join(lines)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
