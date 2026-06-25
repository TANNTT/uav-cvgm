#!/usr/bin/env bash
# Stage 1: train the VisDrone source model for each protocol seed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

SEEDS=${SEEDS:-"0 42 2024"}
for s in $SEEDS; do
  echo "=== Source training (seed $s) ==="
  python experiments/train_source.py --seed "$s"
done
