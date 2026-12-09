#!/usr/bin/env bash
# Usage: bash run_all.sh [DATA_ROOT]   (default: Taimma/dataTaimma) [stages...]     (default stages: 1 2 3)
# Resumable: finished runs (results/*.json) are skipped when re-run.
set -euo pipefail
DEFAULT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dataTaimma"
if [ $# -gt 0 ] && [ -d "$1" ]; then DATA_ROOT="$1"; shift; else DATA_ROOT="$DEFAULT_ROOT"; fi
echo "DATA_ROOT=$DATA_ROOT"
STAGES="${*:-1 2 3}"
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^taimma_p2 " || conda env create -f environment.yml
conda activate taimma_p2
python -c "import torch,timm,torchvision;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'timm',timm.__version__)"
mkdir -p logs
[ -f cache/pv_index.json ] || python prep.py --data_root "$DATA_ROOT" --cache cache 2>&1 | tee logs/prep.log
python run_queue.py --stages $STAGES --cache cache --out results 2>&1 | tee -a logs/queue.log
python make_tables.py --cache cache --out results 2>&1 | tee logs/tables.log
echo "DONE -> results/tables.md"
