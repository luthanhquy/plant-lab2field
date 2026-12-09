#!/usr/bin/env bash
# MixStyle baseline for the TAIMMA p2 revision (reviewer R2): EfficientNetV2-S, 3 seeds.
#   strong + MixStyle (3 runs, ~40 min)  then  swap+cons + MixStyle (3 runs, ~40 min)
# Usage (from this folder):  bash run_mixstyle.sh
# Resumable: finished runs (results/*.json) are skipped. Output: results/tables.md, "Table 8".
set -euo pipefail
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate taimma_p2
mkdir -p logs
python run_queue.py --stages 4 --cache cache --out results 2>&1 | tee -a logs/mixstyle.log
python make_tables.py --cache cache --out results 2>&1 | tee logs/tables.log
echo "DONE -> results/tables.md (Table 8)"
