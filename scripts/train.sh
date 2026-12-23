#!/usr/bin/env bash
# Train and test DLTNet (seed 2021) on one dataset at the horizons of the benchmark, one run after another.
#
#   bash scripts/train.sh ETTh1                       pred_len 96 192 336 720 (PEMS03/04/07/08: 12 24 48 96)
#   bash scripts/train.sh PEMS04 12 48                only these horizons
#   ARGS="--device cpu --threads 4" bash scripts/train.sh Solar      more arguments for run.py
#
# Reads data/ (bash scripts/download_data.sh); writes logs/<dataset>_<pred_len>.log, checkpoints/ and one row per run
# in results/v6/runs.tsv.
set -euo pipefail
cd "$(dirname "$0")/.."
ds=${1:?usage: bash scripts/train.sh <dataset> [pred_len ...]}
shift
case $ds in
  PEMS03|PEMS04|PEMS07|PEMS08) horizons="12 24 48 96" ;;
  *) horizons="96 192 336 720" ;;
esac
[ $# -eq 0 ] || horizons="$*"
mkdir -p logs
for H in $horizons; do
  log="logs/${ds}_${H}.log"
  # shellcheck disable=SC2086
  if python -u run.py --dataset "$ds" --pred_len "$H" ${ARGS:-} > "$log" 2>&1; then
    tail -n 1 "$log"
  else
    echo "$ds pred_len $H failed: see $log"
  fi
done
