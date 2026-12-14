#!/usr/bin/env bash
# Per-epoch probe of the people removed from the WaveTrack train labels (drop 60%), original MVDet / MVDeTr,
# original loss vs AABL (brl, no pseudo labels). Each run writes into its logdir:
#   MultiviewDetector_epXX.pth  (one checkpoint per epoch)   hidden_probe.npz  (q per epoch, y, tau)
#
#   bash setup_env.sh mvdet mvdetr
#   bash run_hidden_probe.sh /path/to/WaveTrack            # folder with Image_subsets/ annotations_positions/ calibrations/
#   bash run_hidden_probe.sh /path/to/WaveTrack mvdet      # only MVDet (or: mvdetr)
#
# Split: chronological, first 80 % of the 870 labelled frames train (696), as in the thesis runs.
set -euo pipefail
cd "$(dirname "$0")"
data=$(realpath "${1:?usage: bash run_hidden_probe.sh <WaveTrack dir> [mvdet|mvdetr]}")
only=${2:-}

# drop_60 labels + hidden.json (seed 1, same RNG as simulate_dropped_annotations.py instance mode)
[ -f "$data/drop_annotations/drop_60/hidden.json" ] ||
    bash run.sh mvdet ../../data_tools/make_wavetrack_drop.py --root "$data" --ratio 60 --train_ratio 0.8 --seed 1

common=(-d wavetrack --data_path "$data" --drop_ratio 60 --train_ratio 0.8 --seed 1)
if [ -z "$only" ] || [ "$only" = mvdet ]; then
    bash run.sh mvdet "${common[@]}" --loss mse 2>&1 | tee hidden_probe_mvdet_mse.log
    bash run.sh mvdet "${common[@]}" --loss brl 2>&1 | tee hidden_probe_mvdet_brl.log
fi
if [ -z "$only" ] || [ "$only" = mvdetr ]; then
    bash run.sh mvdetr "${common[@]}" --loss focal 2>&1 | tee hidden_probe_mvdetr_focal.log
    bash run.sh mvdetr "${common[@]}" --loss brl 2>&1 | tee hidden_probe_mvdetr_brl.log
fi
echo "probe files:"; find models/MVDet/logs models/MVDeTr/logs -name hidden_probe.npz -newer run_hidden_probe.sh
