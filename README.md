# combined-removal

Code of the **combined removal** experiment of the thesis (Section 7.2.5, Table 7.9): on WILDTRACK,
20% of the training frames have all their labels removed, and 20% or 60% of the pedestrians are removed
in the other frames. MVDet and MVDeTr are trained with their original loss and with AABL + PL.

## Layout

```
MVDetBRL/          MVDet + AABL + PL   (from branch duc-psuedo-loss @ 4e67d8a, folder MVDetBRL/)
MVDeTrBRL/         MVDeTr + AABL + PL  (from branch MVDeTr-pseudoloss @ 6085b71, repository root)
tools/missing_annotations/
    make_missing_annotations.py   per-pedestrian features + I/O helpers
    make_strategic_drops.py       `rescue` per-instance removal
    make_combined_drops.py        unlabelled frames + rescue removal -> ready-to-use dataset root
data_splits/
    drop_lists_combined_v1.json   frozen lists used in the report (SHA-256 checked on load)
experiments/combined_removal/
    README.md                     how to reproduce Table 7.9
    run_mvdet.sh, run_mvdetr.sh   one training run per call
```

## Changes compared with the source branches

All changes are marked `# [combined-removal]` and are **off by default**: without the new flags both
detectors behave exactly as in their source branch.

| File | Change |
|---|---|
| `*/multiview_detector/datasets/frameDataset.py` | `unlabelled_frames=True`: a training frame with no annotation file is an *unlabelled* frame (no ground truth), flagged for the trainer |
| `*/multiview_detector/trainer.py` | an unlabelled frame gets only `frame_pseudo_loss` (BEV loss against the pseudo-label map, × `pseudo_loss_weight`), never a ground-truth loss |
| `MVDetBRL/main.py` | `--unlabelled_frames`, `--drop_set <folder>` (any folder under `drop_annotations/`) |
| `MVDeTrBRL/main.py` | `--unlabelled_frames`, `--data_path` (was hard-coded), `--drop_ratio` accepts any folder name |
| `MVDeTrBRL/.../pyeval/evaluateDetection.py` | `np.loadtxt(..., ndmin=2)`: a result file with a single detection no longer crashes the evaluator |

Without `--unlabelled_frames`, the unlabelled frames are not listed at all, so the original loss trains on
the 288 partially labelled frames only. See `experiments/combined_removal/README.md`.
