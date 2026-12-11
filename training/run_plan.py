"""Run the WaveTrack Lite training plan sequentially on one GPU (resumable: finished runs are skipped).

Stage 1, 80/20 (first 80 % of frames train, last 20 % test; final epoch reported):
    mvdetr_full, mvdet_full, bevnet_full (reference, same split)
Stage 2, 100/0 demo checkpoints, only for a model whose stage-1 test MODA >= --gate:
    mvdetr_full100 -> checkpoints/mvdetr_wavetrack_lite.pt, mvdet_full100 -> checkpoints/mvdet_wavetrack_lite.pt
Stage 3, 80/20 backups for questions about missing annotations:
    {mvdetr,mvdet}_drop60            60 % of train people removed, original loss
    {mvdetr,mvdet}_drop60_aabl_pl    same labels + AABL (BRL) + YOLO pseudo labels

    python -m training.run_plan                 # everything
    python -m training.run_plan --only mvdetr_full mvdet_full
    python -m training.summarize                # table of finished runs
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'wavetrack'
PSEUDO = ROOT / 'training' / 'pseudo_cache' / 'wavetrack_yolo26s.json'
DROP_PL = ['--drop-ratio', '60', '--aabl', '--pseudo-cache', '{pseudo}']

PLAN = [
    ('mvdetr_full', ['--arch', 'mvdetr-lite'], None),
    ('mvdet_full', ['--arch', 'mvdet-lite'], None),
    ('bevnet_full', ['--arch', 'bevnet'], None),
    ('mvdetr_full100', ['--arch', 'mvdetr-lite', '--train-ratio', '1.0'], 'mvdetr_full'),
    ('mvdet_full100', ['--arch', 'mvdet-lite', '--train-ratio', '1.0'], 'mvdet_full'),
    ('mvdetr_drop60', ['--arch', 'mvdetr-lite', '--drop-ratio', '60'], None),
    ('mvdet_drop60', ['--arch', 'mvdet-lite', '--drop-ratio', '60'], None),
    ('mvdetr_drop60_aabl_pl', ['--arch', 'mvdetr-lite', *DROP_PL], None),
    ('mvdet_drop60_aabl_pl', ['--arch', 'mvdet-lite', *DROP_PL], None),
]
DEMO_NAMES = {
    'mvdetr_full100': 'mvdetr_wavetrack_lite.pt',
    'mvdet_full100': 'mvdet_wavetrack_lite.pt',
    'mvdetr_drop60': 'mvdetr_wavetrack_lite_drop60.pt',
    'mvdet_drop60': 'mvdet_wavetrack_lite_drop60.pt',
    'mvdetr_drop60_aabl_pl': 'mvdetr_wavetrack_lite_drop60_aabl_pl.pt',
    'mvdet_drop60_aabl_pl': 'mvdet_wavetrack_lite_drop60_aabl_pl.pt',
}


def final_moda(runs, name):
    path = runs / f'{name}.run.json'
    if not path.is_file():
        return None
    test = json.loads(path.read_text(encoding='utf-8')).get('final_test')
    return test['MODA'] if test else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='*', default=None, help='run only these plan entries')
    ap.add_argument('--gate', type=float, default=0.97, help='stage-1 MODA needed before a 100/0 run')
    ap.add_argument('--no-gate', action='store_true', help='run 100/0 entries even without a stage-1 result here')
    ap.add_argument('--runs-dir', default=str(RUNS))
    ap.add_argument('--checkpoints-dir', default=str(ROOT / 'checkpoints'))
    ap.add_argument('--pseudo-cache', default=str(PSEUDO))
    ap.add_argument('--dataset', default=None, help='WaveTrack folder (default: train_lite default)')
    ap.add_argument('--cache-dir', default=None, help='resized image cache folder (default: data/cache)')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='arguments appended to every run')
    args = ap.parse_args()
    runs, pseudo = Path(args.runs_dir), Path(args.pseudo_cache)
    runs.mkdir(parents=True, exist_ok=True)
    common = [*(['--dataset', args.dataset] if args.dataset else []),
              *(['--cache-dir', args.cache_dir] if args.cache_dir else [])]
    unknown = set(args.only or []) - {name for name, _, _ in PLAN}
    if unknown:
        raise SystemExit(f'Unknown plan entries: {sorted(unknown)}')
    for name, run_args, gate_on in PLAN:
        if args.only is not None and name not in args.only:
            continue
        run_args = [a.format(pseudo=pseudo) for a in run_args]
        out = runs / f'{name}.pt'
        if out.with_suffix('.run.json').is_file():
            print(f'[plan] {name}: done, skipped', flush=True)
        else:
            if gate_on is not None and not args.no_gate:
                moda = final_moda(runs, gate_on)
                if moda is None or moda < args.gate:
                    print(f'[plan] {name}: skipped, {gate_on} test MODA {moda} < gate {args.gate}', flush=True)
                    continue
            if '--pseudo-cache' in run_args and not pseudo.is_file():
                print(f'[plan] {name}: skipped, missing {pseudo}', flush=True)
                continue
            command = [args.python, '-u', '-m', 'training.train_lite', *run_args, '--out', str(out), *common,
                       *args.extra]
            print(f'[plan] {name}: {" ".join(command)}', flush=True)
            t = time.time()
            result = subprocess.run(command, cwd=ROOT)
            print(f'[plan] {name}: exit {result.returncode} after {(time.time() - t) / 60:.1f} min', flush=True)
            if result.returncode:
                continue
        if name in DEMO_NAMES and out.is_file():
            target = Path(args.checkpoints_dir) / DEMO_NAMES[name]
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_mtime < out.stat().st_mtime:
                shutil.copy2(out, target)
                print(f'[plan] {name}: copied to {target}', flush=True)


if __name__ == '__main__':
    main()
