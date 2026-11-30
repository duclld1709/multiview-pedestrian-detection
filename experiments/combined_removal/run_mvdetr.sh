#!/usr/bin/env bash
# MVDeTr, combined removal on WILDTRACK (report Table 7.9). One run per call:
#   bash experiments/combined_removal/run_mvdetr.sh <set> <objective> <data_root> <pseudo_cache> [gpu]
#   <set>        frame20_rescue20 | frame20_rescue60
#   <objective>  aabl_pl | original
# Run from the branch root. Threshold 0.6 = MVDeTr default, the one reported in Table 7.9
# (cls_thres is only used at test time, it does not change training).
set -euo pipefail
SET=$1; OBJ=$2; DATA=$(realpath "$3"); CACHE=$(realpath "$4"); GPU=${5:-0}
cd "$(dirname "$0")/../../MVDeTrBRL"

COMMON=(-d wildtrack --data_path "$DATA" --drop_ratio "$SET" --cls_thres 0.6 -j 2)
if [ "$OBJ" = aabl_pl ]; then
  ARGS=(--apply_brl True --brl_pos_thr 0.1 --brl_confuse_thr 0.4 --brl_beta 0.05
        --use_pseudo_labels --pseudo_cache "$CACHE" --pseudo_loss_weight 0.01
        --pseudo_conf_threshold 0.5 --pseudo_sigma_m 0.25 --pseudo_suppress_radius_m 1.0
        --unlabelled_frames)          # unlabelled frames: frame-level pseudo loss only
elif [ "$OBJ" = original ]; then
  ARGS=(--apply_brl False)            # original focal loss; unlabelled frames are skipped
else
  echo "objective must be aabl_pl or original" >&2; exit 1
fi
CUDA_VISIBLE_DEVICES=$GPU python main.py "${COMMON[@]}" "${ARGS[@]}"
