#!/usr/bin/env bash
# Multi-seed protocol runs (seeds 42, 2024 by default; seed 0 already complete).
#
# Stage A: per-seed source training on VisDrone (required for independent W*).
# Stage B: experiments per seed (CVGM v2 protocol throughout).
# Stage C: aggregate Tables A/B/C + Wilcoxon significance.
#
# Usage:
#   conda activate uavcvgm
#   cd /path/to/UAV_Traffic_Monitoring_code
#   bash scripts/03_run_multiseed.sh
#
# Environment overrides:
#   SEEDS="42 2024"          seeds to run (default skips 0 if results exist)
#   EXPS="e1 cvgm e5 e6"     experiment subset
#   SKIP_EXISTING=1          skip when results/<exp>/seed_<s>.json exists (default 1)
#   TRAIN_SOURCE=auto        auto|always|never — per-seed source ckpt (default auto)
#   LOG_DIR=results/logs/multiseed
#
# Minimal stats-focused run (~3–4 days GPU):
#   EXPS="e1 cvgm e5 e6" bash scripts/03_run_multiseed.sh
#
# Full paper suite (~1–2 weeks GPU):
#   EXPS="e1 cvgm e5 e6 e2 e3 e4 e7" bash scripts/03_run_multiseed.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

SEEDS=${SEEDS:-"42 2024"}
EXPS=${EXPS:-"e1 cvgm e5 e6 e2 e3 e4 e7"}
SKIP_EXISTING=${SKIP_EXISTING:-1}
TRAIN_SOURCE=${TRAIN_SOURCE:-auto}
LOG_DIR=${LOG_DIR:-results/logs/multiseed}

mkdir -p "$LOG_DIR"

result_json() {
  local exp="$1" seed="$2"
  case "$exp" in
    cvgm) echo "results/run_cvgm/seed_${seed}.json" ;;
    e1)   echo "results/e1_zero_shot/seed_${seed}.json" ;;
    e2)   echo "results/e2_bn_recalibration/seed_${seed}.json" ;;
    e3)   echo "results/e3_full_finetune/seed_${seed}.json" ;;
    e4)   echo "results/e4_fixed_augmentation/seed_${seed}.json" ;;
    e5)   echo "results/e5_random_search/seed_${seed}.json" ;;
    e6)   echo "results/e6_bayesian_opt/seed_${seed}.json" ;;
    e7)   echo "results/e7_target_ablation/seed_${seed}.json" ;;
    *)    echo "" ;;
  esac
}

source_ckpt_path() {
  echo "results/source/yolo26s_visdrone_seed${1}/weights/best.pt"
}

need_source_training() {
  local seed="$1"
  local ckpt
  ckpt="$(source_ckpt_path "$seed")"
  case "$TRAIN_SOURCE" in
    always) return 0 ;;
    never)  return 1 ;;
    auto|*)
      [[ ! -f "$ckpt" ]]
      ;;
  esac
}

run_source() {
  local seed="$1"
  local log="${LOG_DIR}/source_seed${seed}.log"
  if need_source_training "$seed"; then
    echo "=== [A] Source training seed ${seed} ===" | tee -a "$log"
    python experiments/train_source.py --seed "$seed" 2>&1 | tee -a "$log"
  else
    echo "=== [A] Source seed ${seed}: checkpoint exists, skip ==="
  fi
}

run_exp() {
  local exp="$1" seed="$2"
  local out
  out="$(result_json "$exp" "$seed")"
  if [[ -z "$out" ]]; then
    echo "unknown experiment: $exp" >&2
    return 1
  fi
  if [[ "$SKIP_EXISTING" == "1" && -f "$out" ]]; then
    echo "=== [B] ${exp} seed ${seed}: ${out} exists, skip ==="
    return 0
  fi
  # E7 requires CVGM result for the same seed.
  if [[ "$exp" == "e7" && ! -f "$(result_json cvgm "$seed")" ]]; then
    echo "=== [B] e7 seed ${seed}: run_cvgm/seed_${seed}.json missing — run cvgm first ===" >&2
    return 1
  fi
  local log="${LOG_DIR}/${exp}_seed${seed}.log"
  echo "=== [B] ${exp} seed ${seed} ===" | tee "$log"
  case "$exp" in
    e1)   python experiments/e1_zero_shot.py        --seed "$seed" 2>&1 | tee -a "$log" ;;
    e2)   python experiments/e2_bn_recalibration.py --seed "$seed" 2>&1 | tee -a "$log" ;;
    e3)   python experiments/e3_full_finetune.py    --seed "$seed" 2>&1 | tee -a "$log" ;;
    e4)   python experiments/e4_fixed_augmentation.py --seed "$seed" 2>&1 | tee -a "$log" ;;
    e5)   python experiments/e5_random_search.py    --seed "$seed" 2>&1 | tee -a "$log" ;;
    e6)   python experiments/e6_bayesian_opt.py     --seed "$seed" 2>&1 | tee -a "$log" ;;
    e7)   python experiments/e7_target_ablation.py  --seed "$seed" 2>&1 | tee -a "$log" ;;
    cvgm) python experiments/run_cvgm.py            --seed "$seed" 2>&1 | tee -a "$log" ;;
  esac
}

echo "Multi-seed run: SEEDS=${SEEDS} EXPS=${EXPS} SKIP_EXISTING=${SKIP_EXISTING}"
echo "Logs: ${LOG_DIR}/"

for s in $SEEDS; do
  run_source "$s"
done

for s in $SEEDS; do
  for e in $EXPS; do
    run_exp "$e" "$s"
  done
done

echo "=== [C] Aggregating tables ==="
python experiments/aggregate_results.py 2>&1 | tee "${LOG_DIR}/aggregate.log"
echo "Done. Tables: results/tables/"
