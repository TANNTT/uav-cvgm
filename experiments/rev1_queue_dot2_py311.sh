#!/usr/bin/env bash
# PeerJ CS cs-143686, ban sua 1, DOT 2: them seed 42 va 2024 cho fold 1, 2, 3.
# Chot ngay 03/12/2026, truoc khi co bat ky ket qua dot 2 nao (xem rev1_dot2_ke_hoach.md).
# Tu doi hang doi dot 1 (rev1_queue.sh) ket thuc roi moi chay. Viec da co ket qua thi tu bo qua.
cd <REPO> || exit 1
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PY=<CONDA_ENVS>/uavcvgm/bin/python
"$PY" -c "import sys, ultralytics, optuna; assert sys.version_info[:2]==(3,11) and ultralytics.__version__=='8.4.67'" || { echo "$(date '+%F %T') LOI MOI TRUONG, khong chay" | tee -a results/rev1/logs/queue.log; exit 1; }
LOG=results/rev1/logs
mkdir -p "$LOG"

echo "$(date '+%F %T') DOT 2 DANG CHO DOT 1" | tee -a "$LOG/queue.log"
while pgrep -f 'rev1_queue\.sh' >/dev/null; do sleep 300; done
if ! grep -q 'DOT 1 KET THUC' "$LOG/queue.log"; then
  echo "$(date '+%F %T') CANH BAO: dot 1 dung ma khong co dong DOT 1 KET THUC" | tee -a "$LOG/queue.log"
fi
echo "$(date '+%F %T') BAT DAU DOT 2" | tee -a "$LOG/queue.log"

run() {
  local name="$1"; shift
  echo "$(date '+%F %T') BAT DAU $name" | tee -a "$LOG/queue.log"
  if "$PY" experiments/rev1_run.py "$@" > "$LOG/$name.log" 2>&1; then
    echo "$(date '+%F %T') XONG $name" | tee -a "$LOG/queue.log"
  else
    echo "$(date '+%F %T') LOI $name (xem $LOG/$name.log)" | tee -a "$LOG/queue.log"
  fi
}

# 1. Viec re, giong muc 1 dot 1, cho 6 don vi moi (fold 1..3 x seed 42, 2024)
for s in 42 2024; do
  for k in 1 2 3; do
    run zs_f${k}s$s evalonly --method zero_shot --fold $k --seed $s
    run fa_f${k}s$s evalonly --method fixed_aug --fold $k --seed $s
    for m in val200 testtime; do run bn_${m}_f${k}s$s bn --mode $m --fold $k --seed $s; done
    for m in full_short freeze_backbone head_only; do run ft_${m}_f${k}s$s ft --mode $m --fold $k --seed $s; done
  done
done

# 2. HPO va E3, giong muc 2 dot 1. Xong tron seed 42 (3 fold) truoc roi moi den seed 2024
for s in 42 2024; do
  for k in 1 2 3; do
    for m in cvgm rs tpe; do run ${m}_f${k}s$s hpo --method $m --fold $k --seed $s; done
    run e3_f${k}s$s ft --mode e3 --fold $k --seed $s
  done
done

"$PY" experiments/rev1_stats.py > "$LOG/stats_dot2.log" 2>&1
echo "$(date '+%F %T') DOT 2 KET THUC" | tee -a "$LOG/queue.log"
if [ -x "$HOME/brain/_ops/notify.sh" ]; then
  "$HOME/brain/_ops/notify.sh" "PeerJ rev1: dot 2 xong" 0 results/rev1/tables/rev1_tables.md
fi
