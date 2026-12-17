#!/usr/bin/env bash
# Download the benchmark datasets into data/ in the layout of Time-Series-Library (the paths of
# src/data_provider/data_loader.py), then print the shape of every file.
#
#   bash scripts/download_data.sh                 all of them (about 560 MB on disk, 380 MB to download)
#   bash scripts/download_data.sh PEMS Solar      only these groups: ETT Weather ECL Traffic Exchange Solar PEMS
#
# group     files under data/                                            source
# ETT       ETT-small/ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv            Hugging Face thuml/Time-Series-Library
# Weather   weather/weather.csv
# ECL       electricity/electricity.csv (96 MB)
# Traffic   traffic/traffic.csv (137 MB)
# Exchange  exchange_rate/exchange_rate.csv
# Solar     Solar/solar_AL.txt (180 MB, a 9 MB download)                 GitHub laiguokun/multivariate-time-series-data (gzip)
# PEMS      PEMS/PEMS03.npz PEMS04.npz PEMS07.npz PEMS08.npz (111 MB)    GitHub guoshnBJTU/ASTGNN, then the Hugging Face
#                                                                        copies jimmygao3218/PEMS04, PEMS07, PEMS08
#
# A file that is already there is kept. Without network access, copy the files to the same places by hand (for
# example from the dataset archive of iTransformer or Time-Series-Library).
set -uo pipefail
cd "$(dirname "$0")/.."
ALL="ETT Weather ECL Traffic Exchange Solar PEMS"
SEL=("$@")
[ ${#SEL[@]} -gt 0 ] || read -r -a SEL <<< "$ALL"
D=data
TSL=https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main
FAILED=()

get() {   # get <path under data/> <url> [<url> ...]: the first URL that works
  local rel=$1; shift
  local dest="$D/$rel"
  if [ -s "$dest" ]; then echo "have  $rel"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  for url in "$@"; do
    if curl -fL --retry 2 --connect-timeout 20 -sS -o "$dest.part" "$url"; then
      mv "$dest.part" "$dest"; echo "got   $rel  <- $url"; return 0
    fi
  done
  rm -f "$dest.part"; echo "FAIL  $rel"; FAILED+=("$rel"); return 1
}

for g in "${SEL[@]}"; do
  case $g in
    ETT)      for f in ETTh1 ETTh2 ETTm1 ETTm2; do get "ETT-small/$f.csv" "$TSL/ETT-small/$f.csv"; done ;;
    Weather)  get weather/weather.csv "$TSL/weather/weather.csv" ;;
    ECL)      get electricity/electricity.csv "$TSL/electricity/electricity.csv" ;;
    Traffic)  get traffic/traffic.csv "$TSL/traffic/traffic.csv" ;;
    Exchange) get exchange_rate/exchange_rate.csv "$TSL/exchange_rate/exchange_rate.csv" ;;
    Solar)
      if [ -s "$D/Solar/solar_AL.txt" ]; then echo "have  Solar/solar_AL.txt"
      elif get Solar/solar_AL.txt.gz https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz; then
        gunzip -f "$D/Solar/solar_AL.txt.gz" && echo "      unpacked Solar/solar_AL.txt"
      fi ;;
    PEMS)
      for i in 03 04 07 08; do
        hf=""; [ $i = 03 ] || hf="https://huggingface.co/datasets/jimmygao3218/PEMS$i/resolve/main/PEMS$i.npz"
        # shellcheck disable=SC2086
        get "PEMS/PEMS$i.npz" "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/PEMS$i/PEMS$i.npz" $hf
      done ;;
    *) echo "unknown group '$g'; groups: $ALL"; exit 2 ;;
  esac
done

[ ${#FAILED[@]} -eq 0 ] || echo "not downloaded: ${FAILED[*]} (try again, or copy the files by hand)"
python - <<'EOF'
import os, sys
sys.path.insert(0, ".")
from src.data_provider.data_loader import DATASETS, read_values
for name, (rel, _, shape, _) in DATASETS.items():
    path = os.path.join("data", rel)
    if not os.path.exists(path):
        continue
    got = read_values(path).shape
    print("{:<9} {:<34} {:>6} x {:<4} {}".format(name, rel, *got, "OK" if got == shape else "expected {} x {}".format(*shape)))
EOF
