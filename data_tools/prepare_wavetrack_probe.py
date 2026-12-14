"""Writable WaveTrack copy for training from a read-only source (e.g. /kaggle/input/...).

    python data_tools/prepare_wavetrack_probe.py --src /kaggle/input/.../WaveTrackNew --dst Data/WaveTrackNew

Image_subsets is symlinked, calibrations copied, annotations_positions/<frame>.json copied with a missing
positionID filled from position_m on the ROI grid (positionID = round(Y / cell) * cols + round(X / cell),
the convention of the labelled files); other files there (e.g. *.review-backup) are skipped.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_tools.wave_tool.dataset import Dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    (dst / 'annotations_positions').mkdir(parents=True, exist_ok=True)
    if not (dst / 'Image_subsets').exists():
        os.symlink(src / 'Image_subsets', dst / 'Image_subsets', target_is_directory=True)
    shutil.copytree(src / 'calibrations', dst / 'calibrations', dirs_exist_ok=True)

    grid = Dataset(src, labels=src / 'annotations_positions', kind='wavetrack')
    x0, y0 = grid.roi['x0'], grid.roi['y0']
    files = filled = 0
    for path in sorted((src / 'annotations_positions').glob('*.json')):
        if not path.stem.isdigit():
            continue
        people = json.loads(path.read_text(encoding='utf-8-sig'))
        for person in people:
            if not isinstance(person.get('positionID'), int):
                x, y = person['position_m']
                col, row = round((x - x0) / grid.cell), round((y - y0) / grid.cell)
                if not (0 <= row < grid.rows and 0 <= col < grid.cols):
                    raise ValueError(f'{path.name}: position_m {person["position_m"]} outside the ROI grid')
                person['positionID'] = row * grid.cols + col
                filled += 1
        (dst / 'annotations_positions' / path.name).write_text(json.dumps(people), encoding='utf-8')
        files += 1
    print(f'{dst}: {files} label files, {filled} positionID filled from position_m')


if __name__ == '__main__':
    main()
