#!/usr/bin/env bash
# MVDet, combined removal on WILDTRACK (report Table 7.9). One run per call:
#   bash experiments/combined_removal/run_mvdet.sh <set> <objective> <data_root> <pseudo_cache> [gpu]
#   <set>        frame20_rescue20 | frame20_rescue60
#   <objective>  aabl_pl | original
# Run from the branch root. Threshold 0.4 = MVDet default, the one reported in Table 7.9.
set -euo pipefail
SET=$1; OBJ=$2; DATA=$(realpath "$3"); CACHE=$(realpath "$4"); GPU=${5:-0}
cd "$(dirname "$0")/../../MVDetBRL"

COMMON=(-d wildtrack --data_path "$DATA" --drop_set "$SET" -j 2
        --cls_thres 0.4 --alpha 1.0 --variant default --arch resnet18 --epochs 10 --lr 0.1
        --weight_decay 0.0005 --momentum 0.5 --log_interval 10 --seed 1)
if [ "$OBJ" = aabl_pl ]; then
  ARGS=(--loss brl --brl_pos_thr 0.1 --brl_confuse_thr 0.3 --brl_beta 0.1
        --use_pseudo_labels --pseudo_cache "$CACHE" --pseudo_loss_weight 0.01
        --pseudo_conf_threshold 0.5 --pseudo_sigma_m 0.5 --pseudo_suppress_radius_m 1.0
        --unlabelled_frames)          # unlabelled frames: frame-level pseudo loss only
elif [ "$OBJ" = original ]; then
  ARGS=(--loss mse)                   # original MSE loss; unlabelled frames are skipped
else
  echo "objective must be aabl_pl or original" >&2; exit 1
fi
CUDA_VISIBLE_DEVICES=$GPU python main.py "${COMMON[@]}" "${ARGS[@]}"
