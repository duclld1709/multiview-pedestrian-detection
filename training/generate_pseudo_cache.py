"""Offline YOLO person boxes for pseudo-label (PL) supervision on a Wildtrack-style image subset.

Same format and defaults as data_tools/generate_pseudo_cache.py on the `original` branch
(yolo26s, imgsz 1280, conf 0.2, class person; boxes in native image pixels), so every model
projects the same detections to its own BEV grid. Needs `ultralytics` (e.g. the `vts` env):

    python training/generate_pseudo_cache.py --data_root F:/thesis_dataset/WaveTrack-003/WaveTrack \
        --weights F:/thesis_dataset/model_weights/yolo26s.pt --output training/pseudo_cache/wavetrack_yolo26s.json
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--weights', default='yolo26s.pt')
    ap.add_argument('--confidence', type=float, default=0.2)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--device', default='0')
    ap.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()

    root = Path(args.data_root)
    cameras = sorted((root / 'Image_subsets').glob('C*'), key=lambda p: int(p.name[1:]))
    items = [(int(path.stem), int(cam.name[1:]) - 1, path)
             for cam in cameras for path in sorted(cam.iterdir()) if path.stem.isdigit() and path.suffix.lower() in ('.png', '.jpg', '.jpeg')]
    model = YOLO(args.weights)
    detections = {}
    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        results = model.predict(source=[str(p) for _, _, p in chunk], classes=[0], conf=args.confidence,
                                imgsz=args.imgsz, device=args.device, verbose=False)
        for (frame, camera, _), result in zip(chunk, results):
            boxes = result.boxes
            rows = []
            if boxes is not None and len(boxes):
                rows = [list(map(float, xyxy)) + [float(score)]
                        for xyxy, score in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist())]
            detections.setdefault(str(frame), {})[str(camera)] = rows
        if start // args.batch % 50 == 0:
            print(f'{start + len(chunk)}/{len(items)} images', flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'version': 1, 'dataset': root.name.lower(), 'weights': Path(args.weights).name,
                                  'confidence': args.confidence, 'imgsz': args.imgsz,
                                  'detections': detections}), encoding='utf-8')
    print(f'Wrote {len(items)} camera frames to {output}')


if __name__ == '__main__':
    main()
