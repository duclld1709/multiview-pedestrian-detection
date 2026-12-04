# TrackTacular :octopus:

**Lifting Multi-View Detection and Tracking to the Bird’s Eye View**

[Torben Teepe](https://github.com/tteepe),
[Philipp Wolters](https://github.com/phi-wol),
[Johannes Gilg](https://github.com/Blueblue4),
[Fabian Herzog](https://github.com/fubel),
Gerhard Rigoll

[![arxiv](https://img.shields.io/badge/arXiv-2403.12573-red)](https://arxiv.org/abs/2403.12573)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/lifting-multi-view-detection-and-tracking-to/multi-object-tracking-on-wildtrack)](https://paperswithcode.com/sota/multi-object-tracking-on-wildtrack?p=lifting-multi-view-detection-and-tracking-to)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/lifting-multi-view-detection-and-tracking-to/multi-object-tracking-on-multiviewx)](https://paperswithcode.com/sota/multi-object-tracking-on-multiviewx?p=lifting-multi-view-detection-and-tracking-to)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/lifting-multi-view-detection-and-tracking-to/multiview-detection-on-multiviewx)](https://paperswithcode.com/sota/multiview-detection-on-multiviewx?p=lifting-multi-view-detection-and-tracking-to)

> [!TIP]
> This work is an extension of your previous work [EarlyBird  🦅](https://github.com/tteepe/EarlyBird).
> Feel free to check it out and extend our multi-view object detection and tracking pipeline on other datasets!

![Overview](imgs/overview.svg)

## Usage

### Getting Started
1. Install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA support
    ```shell
   pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```
2. Install [mmcv](https://mmcv.readthedocs.io/en/latest/get_started/installation.html#install-with-pip) with CUDA support
   ```shell
   pip install mmcv==2.0.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
   ```
3. Install remaining dependencies
   ```shell
   pip install -r requirements.txt
   ```

### Training
```shell
python world_track.py fit -c configs/t_fit.yml \
    -c configs/d_{multiviewx,wildtrack,synthehicle}.yml \
    -c configs/m_{mvdet,segnet,liftnet,bevformer}.yml
```
### Testing
```shell
python world_track.py test -c model_weights/config.yaml \
    --ckpt model_weights/model-epoch=35-val_loss=6.50.ckpt
```

### Disable tracking loss

Add `--model.use_tracking_loss false` to the training command, or set
`use_tracking_loss: false` under `model` in the YAML configuration.
The default is `true`. Disabling it skips the motion-offset loss and its learned
uncertainty term in training and validation. Detection losses remain active.
Temporal caching is controlled separately by `--model.use_temporal_cache`.
The tracker still runs during testing.

## BRL (this fork)
Training with missing annotations. With `--data.init_args.drop_ratio 20/45/60` the train split reads
`<data_dir>/drop_annotations/drop_XX/annotations_positions`; validation and test always use the full annotations.

`--model.heatmap_loss focal` is the original CornerNet focal loss. `--model.heatmap_loss brl` (default) adds Background
Recalibration: background pixels (GT heatmap `< brl_pos_thr`, default 0.1) whose prediction is `>= brl_confuse_thr`
(default 0.4) are treated as possibly unlabelled people and pulled toward 1 through the positive focal branch with
weight `brl_beta` (default 0.05). `--model.brl_no_mirror true` instead keeps confuse pixels on the focal negative branch,
down-weighted by `brl_beta`. It applies to the BEV and per-view center heatmaps. Without confuse pixels it equals the
focal loss. The ablation uses the `mvdet` architecture for every run.

```shell
python world_track.py fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.drop_ratio 60 --model.heatmap_loss focal
python world_track.py fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.drop_ratio 60 --model.heatmap_loss brl
```

Evaluation protocol for comparing runs:
- The validation split is the test split (last 10% of frames), so test **`last.ckpt`** of every run instead of the
  checkpoints with the best `val_center`.
- `val_center` and `val_loss` always use the plain focal loss for the center heatmaps, so they are comparable between
  focal and BRL runs.
- Known limitation: dropped labels are removed independently per frame, so a person kept in frame t but dropped in
  frame t-1 gets a zero motion-offset target (as people entering the scene do in the original code). Every
  configuration shares this, and detection (MODA) is the main metric.

### Offline detector pseudo labels
Pseudo labels are an optional add-on to either center loss (`focal + pseudo`, `brl + pseudo`), applied to the BEV center
heatmap of the train split only. Without them the loss runs its original code path. Enable both switches:

```shell
python world_track.py fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.drop_ratio 60 --model.heatmap_loss brl \
    --data.init_args.pseudo_cache <cache.json> --model.use_pseudo_labels true
```

Person boxes with score at least 0.5 are projected from their bottom centres to BEV cells.
The native GT kernel produces a unit Gaussian at each retained cell. Pixel-wise maxima across views
give the target and the score-weighted confidence map. With `pseudo_suppress_radius_m=0`,
centres landing on observed GT cells are discarded and both maps are zero at those cells.
The pseudo loss is the confidence-weighted native loss normalized per frame by the number of distinct unit peaks (at least one in the denominator).
It is added independently to the base loss with `pseudo_loss_weight=0.01`.

### Ablation
Common flags: `-c configs/t_fit.yml -c configs/d_{wildtrack,multiviewx}.yml -c configs/m_mvdet.yml
--data.init_args.drop_ratio {0,20,45,60}`; `P` = `--data.init_args.pseudo_cache <cache.json> --model.use_pseudo_labels true`.
Every run uses the `mvdet` architecture. Test `last.ckpt` of every run. Each run's settings are saved in its
`lightning_logs/version_N/config.yaml`.

| # | Configuration | Question | Flags |
|---|---|---|---|
| 1 | Focal | original baseline | `--model.heatmap_loss focal` |
| 2 | BRL | effect of BRL | `--model.heatmap_loss brl` |
| 3 | BRL, no mirror | is mirroring confuse pixels toward 1 needed? | `--model.heatmap_loss brl --model.brl_no_mirror true` |
| 4 | Focal + pseudo | effect of pseudo labels on focal | `--model.heatmap_loss focal P` |
| 5 | BRL + pseudo | full method | `--model.heatmap_loss brl P` |

Rows 1, 2, 4, 5 form the 2x2 factorial (center loss x pseudo labels).
Example (row 5):
```shell
python world_track.py fit -c configs/t_fit.yml -c configs/d_wildtrack.yml -c configs/m_mvdet.yml \
    --data.init_args.drop_ratio 60 --model.heatmap_loss brl \
    --data.init_args.pseudo_cache <cache.json> --model.use_pseudo_labels true
```

### Tests
`python tests/test_brl_focal_loss.py` (from `WorldTrack/`) checks that BRL equals the focal loss when no pixel is
confuse, and the confuse term otherwise.
`python tests/test_heatmap_loss.py` checks that the losses without pseudo labels match the previous ones exactly,
the pseudo terms, and that pseudo peaks land on the same cells as GT through the augmentation.

## Acknowledgement
- [Simple-BEV](https://simple-bev.github.io): Adam W. Harley
- [MVDeTr](https://github.com/hou-yz/MVDeTr): Yunzhong Hou

## Citation
```bibtex
@article{teepe2023lifting,
      title={Lifting Multi-View Detection and Tracking to the Bird's Eye View}, 
      author={Torben Teepe and Philipp Wolters and Johannes Gilg and Fabian Herzog and Gerhard Rigoll},
      year={2024},
      eprint={2403.12573},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
