#!/usr/bin/env bash
# Stage 0: build unified-taxonomy YOLO datasets + fixed target val/test splits.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

echo "[1/4] Preparing VisDrone (source)..."
python -m uav_cvgm.data.prepare_visdrone

echo "[2/4] Preparing TAI (Spain target)..."
python -m uav_cvgm.data.prepare_tai

echo "[3/4] Preparing UIT-ADrone (Vietnam target)..."
python -m uav_cvgm.data.prepare_uit --source converted

echo "[4/4] Building fixed target val/test splits..."
python -m uav_cvgm.data.build_target_splits

echo "Done. Processed datasets under data/processed/."
