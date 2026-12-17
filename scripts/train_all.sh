#!/usr/bin/env bash
# Train and test DLTNet (seed 2021) on every benchmark dataset at its horizons: bash scripts/train.sh for each dataset.
#
#   bash scripts/train_all.sh                         all 13 datasets, one run after another
#   bash scripts/train_all.sh ETTh1 Weather PEMS04    only these
#
# ECL, Traffic, PEMS07 and Solar have hundreds of variables: on a CPU a run takes hours, so use a GPU for them.
set -euo pipefail
cd "$(dirname "$0")/.."
datasets="${*:-ETTh1 ETTh2 ETTm1 ETTm2 Weather Exchange ECL Traffic Solar PEMS03 PEMS04 PEMS07 PEMS08}"
for ds in $datasets; do
  bash scripts/train.sh "$ds"
done
