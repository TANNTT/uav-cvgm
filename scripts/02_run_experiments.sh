#!/usr/bin/env bash
# Stage 2: run all cross-geographical experiments (E1-E7 + CVGM) across seeds,
# then aggregate Tables A/B/C and significance tests.
#
# Priority order follows the experimental-design doc:
#   must-have  : E1, E3, E7, CVGM, E5
#   near-free  : E2
#   nice-to-have: E4, E6
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

SEEDS=${SEEDS:-"0 42 2024"}
# Space-separated subset of experiments to run.
EXPS=${EXPS:-"e1 cvgm e7 e3 e5 e2 e4 e6"}

run_one() {
  local exp="$1" seed="$2"
  case "$exp" in
    e1)   python experiments/e1_zero_shot.py        --seed "$seed" ;;
    e2)   python experiments/e2_bn_recalibration.py --seed "$seed" ;;
    e3)   python experiments/e3_full_finetune.py    --seed "$seed" ;;
    e4)   python experiments/e4_fixed_augmentation.py --seed "$seed" ;;
    e5)   python experiments/e5_random_search.py    --seed "$seed" ;;
    e6)   python experiments/e6_bayesian_opt.py     --seed "$seed" ;;
    e7)   python experiments/e7_target_ablation.py  --seed "$seed" ;;
    cvgm) python experiments/run_cvgm.py            --seed "$seed" ;;
    *) echo "unknown experiment: $exp" >&2; return 1 ;;
  esac
}

for s in $SEEDS; do
  for e in $EXPS; do
    echo "=== $e (seed $s) ==="
    run_one "$e" "$s"
  done
done

echo "=== Aggregating tables ==="
python experiments/aggregate_results.py
echo "Tables written to results/tables/."
