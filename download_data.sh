#!/usr/bin/env bash
# Download PlantVillage (raw images + leaf map) and PlantDoc (classification + detection).
# Usage: bash download_data.sh DATA_ROOT
set -euo pipefail
ROOT="${1:?usage: bash download_data.sh DATA_ROOT}"
mkdir -p "$ROOT" && cd "$ROOT"
if [ ! -d plantvillage/raw/color ]; then
  echo "[PlantVillage] sparse clone (about 2 GB)..."
  git clone --filter=blob:none --no-checkout --depth 1 \
      https://github.com/spMohanty/PlantVillage-Dataset.git plantvillage
  cd plantvillage
  git sparse-checkout init --no-cone
  printf '/raw/color/\n/raw/segmented/\n/leaf-map.json\n' > .git/info/sparse-checkout
  git checkout
  cd ..
fi
[ -d plantdoc_cls ] || git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git plantdoc_cls
[ -d plantdoc_det ] || git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git plantdoc_det
echo "Done: $ROOT"
