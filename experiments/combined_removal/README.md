# Combined removal on WILDTRACK (Table 7.9)

## Setting

- 360 training frames, 40 test frames (test labels complete).
- **Unlabelled frames:** 72 of the 360 training frames (20%), drawn at random (seed 2026), the same for
  every run. All their labels are removed and no annotation file is written.
- **Labelled frames:** in each of the other 288 frames, 20% or 60% of the pedestrians are removed
  (`rescue` strategy, `tools/missing_annotations/make_strategic_drops.py`).

| Set | Labels kept (of 8566) | SHA-256 of the lists |
|---|---|---|
| `frame20_rescue20` | 5465 | `066052ce…` |
| `frame20_rescue60` | 2723 | `2febb989…` |

| Objective | Unlabelled frames | Labelled frames |
|---|---|---|
| Original loss (`original`) | skipped (288 frames / epoch) | MSE (MVDet) or focal loss (MVDeTr) |
| AABL + PL (`aabl_pl`) | frame-level pseudo loss only, weight 0.01 (360 frames / epoch) | AABL + PL |

## Reproduce

Requirements: a CUDA GPU, PyTorch, `kornia>=0.8,<0.9` (0.9 gives NaN in `warp_perspective`),
`opencv-python`, `ultralytics`. For MVDeTr, build the deformable attention op once:

```bash
cd MVDeTrBRL/multiview_detector/models/ops && pip install . --no-build-isolation && cd -
```

1. Pseudo-label cache (YOLO `yolo26s.pt`, once, shared by both detectors):

```bash
python MVDeTrBRL/generate_pseudo_cache.py --dataset wildtrack --data_root /path/to/Wildtrack \
    --output pseudo_cache/wildtrack_yolo26s.json --device 0
```

2. Dataset root with both sets (symlinks to the images, frozen lists applied and checked):

```bash
python tools/missing_annotations/make_combined_drops.py --root /path/to/Wildtrack \
    --pseudo-cache pseudo_cache/wildtrack_yolo26s.json \
    --frozen data_splits/drop_lists_combined_v1.json --out /path/to/Wildtrack_combined
```

3. Train (8 runs; one per call, run from the branch root):

```bash
for SET in frame20_rescue20 frame20_rescue60; do
  for OBJ in aabl_pl original; do
    bash experiments/combined_removal/run_mvdet.sh  $SET $OBJ /path/to/Wildtrack_combined pseudo_cache/wildtrack_yolo26s.json 0
    bash experiments/combined_removal/run_mvdetr.sh $SET $OBJ /path/to/Wildtrack_combined pseudo_cache/wildtrack_yolo26s.json 0
  done
done
```

The final test line of each log is the result. Detection threshold: 0.4 for MVDet, 0.6 for MVDeTr (the
default of each detector). For AABL + PL, the log shows `frame: 360` for the training set; for the
original loss, `frame: 288`.

## Results (report Table 7.9, final checkpoint after 10 epochs, single run)

| Detector | Objective | 20%: MODA | MODP | Prec. | Rec. | 60%: MODA | MODP | Prec. | Rec. |
|---|---|---|---|---|---|---|---|---|---|
| MVDet | Original loss | 81.0 | 72.1 | 93.8 | 86.8 | 31.5 | 72.5 | 97.8 | 32.2 |
| MVDet | AABL + PL | **86.7** | 74.3 | 93.3 | 93.4 | **70.0** | 73.7 | 94.3 | 74.5 |
| MVDeTr | Original loss | 44.2 | 83.2 | 96.3 | 46.0 | 0.0 | 0.0† | 0.0† | 0.0 |
| MVDeTr | AABL + PL | **89.5** | 81.4 | 92.9 | 97.0 | **88.8** | 81.0 | 94.0 | 94.9 |

† No detection above the threshold: precision and MODP are undefined and reported as 0 by the evaluator.

Notes: one run per configuration; the two objectives do not train on the same number of frames
(288 vs 360 per epoch); MODA is compared between objectives of the same detector, not across detectors.
