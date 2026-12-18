"""Run the WaveTrack Lite training plan sequentially on one GPU (resumable: finished runs are skipped).

Stage 1, 80/20 (first 80 % of frames train, last 20 % test; final epoch reported):
    mvdetr_full, mvdet_full, bevnet_full (reference, same split)
Stage 2, 100/0 demo checkpoints, only for a model whose stage-1 test MODA >= --gate:
    mvdetr_full100 -> checkpoints/mvdetr_wave_full.pt, mvdet_full100 -> checkpoints/mvdet_wave_full.pt
Stage 3, 80/20 backups for questions about missing annotations:
    {mvdetr,mvdet}_drop60            60 % of train people removed, original loss
    {mvdetr,mvdet}_drop60_aabl_pl    same labels + AABL (BRL) + YOLO pseudo labels
                                     (mvdetr: decode threshold 0.6 as in the original MVDeTr; all others 0.4)
Stage 4, WaveTrack only, split of the original BEVNet demo checkpoint (bevnet_wave_s4test.pt): last 87 frames test
    {mvdetr,mvdet,bevnet}_s4test, {mvdetr,mvdet}_s4test_drop60, {mvdetr,mvdet}_s4test_drop60_aabl_pl
Stage 5, WaveTrack only, 80/20, the original AABL schedule (MVDeTr: 10 epochs) for every arm of the comparison:
    {mvdet,mvdetr}_full_e10              full labels (upper bound)
    {mvdet,mvdetr}_drop60_e10            60 % of train people removed (lower bound)
    {mvdet,mvdetr}_drop60_aabl_pl_e10    + AABL + PL;  _drop60_aabl_e10 / _drop60_pl_e10: each part alone
    (mvdetr runs with AABL or PL decode at 0.6 as in the original MVDeTr)
Stage 6 (ROBUST, run only when named with --only), WaveTrack, 80/20, 10 epochs, original loss and AABL + PL:
    {arch}_nested{20,45,60}_s{1,2,3}[_aabl_pl]_e10   nested random removal (45 % subset of 60 %), drop seed s,
                                                     training seed s - 1: mean +- std over 3 seeds
    {arch}_{group,few_views,occluded,small_bbox}60[_aabl_pl]_e10   non-random removal at 60 % (report V.2.2.3);
                                                     random control: {arch}_nested60_s1[_aabl_pl]_e10
    {arch}_frame20_nested{20,60}[_aabl_pl]_e10        20 % of train frames excluded + nested removal (V.2.2.2)
Stage 7 (MEANMAX, run only when named with --only), WaveTrack, 80/20, 10 epochs: stage 5 with BEVNet's mean/max view
fusion instead of MVDet's concatenation, so cameras can be switched off in the demo
    mvdet_meanmax_{full,drop60,drop60_aabl_pl,drop60_aabl,drop60_pl}_e10
Stage 8 (BEVNET, run only when named with --only), WaveTrack, 80/20, 10 epochs: the same five arms with the original
BEVNet (ResNet-18, mean/max fusion, CenterNet focal loss, sigma 0.10 m; AABL = BRL focal, PL = focal on logits),
decoded at BEVNet's 0.4. bevnet_full (stage 1, 40 epochs) stays as the long-schedule reference.
    bevnet_{full,drop60,drop60_aabl_pl,drop60_aabl,drop60_pl}_e10

    python -m training.run_plan                 # everything (WaveTrack)
    python -m training.run_plan --preset wildtrack --dataset <Wildtrack> --runs-dir runs/wildtrack --pseudo-cache <json>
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
S4TEST = ['--test-frames', '87']

PLAN = [
    ('mvdetr_full', ['--arch', 'mvdetr-lite'], None),
    ('mvdet_full', ['--arch', 'mvdet-lite'], None),
    ('bevnet_full', ['--arch', 'bevnet'], None),
    ('mvdetr_full100', ['--arch', 'mvdetr-lite', '--train-ratio', '1.0'], 'mvdetr_full'),
    ('mvdet_full100', ['--arch', 'mvdet-lite', '--train-ratio', '1.0'], 'mvdet_full'),
    ('mvdetr_drop60', ['--arch', 'mvdetr-lite', '--drop-ratio', '60'], None),
    ('mvdet_drop60', ['--arch', 'mvdet-lite', '--drop-ratio', '60'], None),
    # MVDeTr's original AABL+PL setting decodes at its default cls_thres 0.6; every other run uses BEVNet's 0.4
    ('mvdetr_drop60_aabl_pl', ['--arch', 'mvdetr-lite', *DROP_PL, '--thresh', '0.6'], None),
    ('mvdet_drop60_aabl_pl', ['--arch', 'mvdet-lite', *DROP_PL], None),
    # WaveTrack, split of the original BEVNet checkpoint (bevnet_wave_s4test.pt: train_bev --test-segments 4
    # --test-frames 87): the last 87 labelled frames (tail of segment 4, the last segment) test, the rest train
    ('mvdetr_s4test', ['--arch', 'mvdetr-lite', *S4TEST], None),
    ('mvdet_s4test', ['--arch', 'mvdet-lite', *S4TEST], None),
    ('bevnet_s4test', ['--arch', 'bevnet', *S4TEST], None),
    ('mvdetr_s4test_drop60', ['--arch', 'mvdetr-lite', *S4TEST, '--drop-ratio', '60'], None),
    ('mvdet_s4test_drop60', ['--arch', 'mvdet-lite', *S4TEST, '--drop-ratio', '60'], None),
    ('mvdetr_s4test_drop60_aabl_pl', ['--arch', 'mvdetr-lite', *S4TEST, *DROP_PL, '--thresh', '0.6'], None),
    ('mvdet_s4test_drop60_aabl_pl', ['--arch', 'mvdet-lite', *S4TEST, *DROP_PL], None),
    # 40 epochs memorize the missing labels (monitor MODA falls after epoch 15 with and without AABL+PL);
    # the original AABL+PL setting (MVDeTr) trains 10 epochs. Both arms use it, fixed before seeing their results.
    *[(f'{arch}_{variant}_e10', ['--arch', f'{arch}-lite', *extra, '--epochs', '10',
                                 *(['--thresh', '0.6'] if arch == 'mvdetr' and 'drop60_' in variant else [])], None)
      for arch in ('mvdetr', 'mvdet') for variant, extra in (
          ('full', []),
          ('drop60', ['--drop-ratio', '60']),
          ('drop60_aabl_pl', DROP_PL),
          ('drop60_aabl', ['--drop-ratio', '60', '--aabl']),
          ('drop60_pl', ['--drop-ratio', '60', '--pseudo-cache', '{pseudo}']))],
]


def robust_runs(arch):
    base = ['--arch', f'{arch}-lite', '--epochs', '10']
    aabl_pl = ['--aabl', '--pseudo-cache', '{pseudo}', *(['--thresh', '0.6'] if arch == 'mvdetr' else [])]
    runs = []
    for objective, extra in (('', []), ('_aabl_pl', aabl_pl)):
        runs += [(f'{arch}_nested{r}_s{s}{objective}_e10',
                  [*base, '--drop-ratio', str(r), '--drop-mode', 'nested', '--drop-seed', str(s), '--seed', str(s - 1),
                   *extra], None) for r in (20, 45, 60) for s in (1, 2, 3)]
        runs += [(f'{arch}_{mode}60{objective}_e10', [*base, '--drop-ratio', '60', '--drop-mode', mode, *extra], None)
                 for mode in ('group', 'few_views', 'occluded', 'small_bbox')]
        runs += [(f'{arch}_frame20_nested{r}{objective}_e10',
                  [*base, '--exclude-frames', '20', '--drop-ratio', str(r), '--drop-mode', 'nested', *extra], None)
                 for r in (20, 60)]
    return runs


# The five arms of the 10-epoch comparison: ceiling, floor, method, and each part of the method alone.
VARIANTS = (
    ('full', []),
    ('drop60', ['--drop-ratio', '60']),
    ('drop60_aabl_pl', DROP_PL),
    ('drop60_aabl', ['--drop-ratio', '60', '--aabl']),
    ('drop60_pl', ['--drop-ratio', '60', '--pseudo-cache', '{pseudo}']),
)
MEANMAX = [(f'mvdet_meanmax_{variant}_e10', ['--arch', 'mvdet-lite', '--fusion', 'meanmax', *extra, '--epochs', '10'], None)
           for variant, extra in VARIANTS]
BEVNET = [(f'bevnet_{variant}_e10', ['--arch', 'bevnet', *extra, '--epochs', '10'], None)
          for variant, extra in VARIANTS]
ROBUST = robust_runs('mvdet') + robust_runs('mvdetr') + MEANMAX + BEVNET  # only when named with --only
WAVETRACK_ONLY = {name for name, _, _ in PLAN + ROBUST if '_s4test' in name or name.endswith('_e10')}
DEMO_NAMES = {
    'mvdetr_full': 'mvdetr_wave_80-20.pt',
    'mvdet_full': 'mvdet_wave_80-20.pt',
    'bevnet_full': 'bevnet_wave_80-20.pt',
    'mvdetr_full100': 'mvdetr_wave_full.pt',
    'mvdet_full100': 'mvdet_wave_full.pt',
    'mvdetr_drop60': 'mvdetr_wave_drop60.pt',
    'mvdet_drop60': 'mvdet_wave_drop60.pt',
    'mvdetr_drop60_aabl_pl': 'mvdetr_wave_drop60_aabl_pl.pt',
    'mvdet_drop60_aabl_pl': 'mvdet_wave_drop60_aabl_pl.pt',
    'mvdetr_s4test': 'mvdetr_wave_s4test.pt',
    'mvdet_s4test': 'mvdet_wave_s4test.pt',
    'bevnet_s4test': 'bevnet_wave_s4test_retrain.pt',  # bevnet_wave_s4test.pt is the original demo_org model
    'mvdetr_s4test_drop60': 'mvdetr_wave_s4test_drop60.pt',
    'mvdet_s4test_drop60': 'mvdet_wave_s4test_drop60.pt',
    'mvdetr_s4test_drop60_aabl_pl': 'mvdetr_wave_s4test_drop60_aabl_pl.pt',
    'mvdet_s4test_drop60_aabl_pl': 'mvdet_wave_s4test_drop60_aabl_pl.pt',
}
DEMO_NAMES.update({name: f'{name.split("_", 1)[0]}_wave_{name.split("_", 1)[1]}.pt'
                   for name, _, _ in PLAN if name.endswith('_e10')})
# The demo runs only the mean/max models, under short names: mvdet_meanmax_drop60_aabl_pl_e10 -> mvdet_wave_drop60_aabl_pl.pt
# (these replace the concat-era files of the same names).
DEMO_NAMES.update({name: f'mvdet_wave_{name[len("mvdet_meanmax_"):-len("_e10")]}.pt' for name, _, _ in MEANMAX})
# BEVNet 10-epoch arms, short names too: bevnet_drop60_aabl_pl_e10 -> bevnet_wave_drop60_aabl_pl.pt
DEMO_NAMES.update({name: f'bevnet_wave_{name[len("bevnet_"):-len("_e10")]}.pt' for name, _, _ in BEVNET})

# BEVNet's per-dataset settings (D:/demo_org train_bev.py, as stored in its wavetrack/wildtrack/multiviewx
# checkpoints), placed before each run's own arguments so a run's --train-ratio 1.0 still wins.
#   WaveTrack:   960x544, 5 cm BEV, batch 2; split 80/20 as requested for this study
#   Wildtrack / MultiviewX: 640x360, 10 cm BEV, batch 1, first 90 % train / last 10 % (40 frames) test
BENCHMARK_ARGS = ['--img-w', '640', '--bev-cell', '0.1', '--bs', '1', '--train-ratio', '0.9']
DATASET_ARGS = {
    'wavetrack': ['--img-w', '960', '--bev-cell', '0.05', '--bs', '2', '--train-ratio', '0.8'],
    'wildtrack': BENCHMARK_ARGS,
    'multiviewx': BENCHMARK_ARGS,
}


def demo_name(run, key='wavetrack'):
    """Demo checkpoint file of a plan entry for dataset `key`, e.g. mvdet_wildtrack_lite_drop60.pt."""
    if key == 'wavetrack':
        return DEMO_NAMES[run]
    arch, variant = run.split('_', 1)
    suffix = {'full': '_split90', 'full100': '', 'drop60': '_drop60',
              'drop60_aabl_pl': '_drop60_aabl_pl'}[variant]
    return f'{arch}_{key}_lite{suffix}.pt'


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
    ap.add_argument('--dataset', default=None, help='dataset folder (default: train_lite default, WaveTrack)')
    ap.add_argument('--preset', choices=list(DATASET_ARGS), default='wavetrack',
                    help='BEVNet settings and demo checkpoint names of this dataset')
    ap.add_argument('--cache-dir', default=None, help='resized image cache folder (default: data/cache)')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='arguments appended to every run')
    args = ap.parse_args()
    runs, pseudo = Path(args.runs_dir), Path(args.pseudo_cache)
    runs.mkdir(parents=True, exist_ok=True)
    common = [*(['--dataset', args.dataset] if args.dataset else []),
              *(['--cache-dir', args.cache_dir] if args.cache_dir else [])]
    unknown = set(args.only or []) - {name for name, _, _ in PLAN + ROBUST}
    if unknown:
        raise SystemExit(f'Unknown plan entries: {sorted(unknown)}')
    for name, run_args, gate_on in PLAN + ROBUST:
        if (name not in args.only) if args.only is not None else (name, run_args, gate_on) in ROBUST:
            continue
        if name in WAVETRACK_ONLY and args.preset != 'wavetrack':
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
            command = [args.python, '-u', '-m', 'training.train_lite', *DATASET_ARGS[args.preset], *run_args,
                       '--out', str(out), *common, *args.extra]
            print(f'[plan] {name}: {" ".join(command)}', flush=True)
            t = time.time()
            result = subprocess.run(command, cwd=ROOT)
            print(f'[plan] {name}: exit {result.returncode} after {(time.time() - t) / 60:.1f} min', flush=True)
            if result.returncode:
                continue
        if name in DEMO_NAMES and out.is_file():
            target = Path(args.checkpoints_dir) / demo_name(name, args.preset)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_mtime < out.stat().st_mtime:
                shutil.copy2(out, target)
                print(f'[plan] {name}: copied to {target}', flush=True)


if __name__ == '__main__':
    main()
