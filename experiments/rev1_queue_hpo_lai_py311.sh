#!/usr/bin/env bash
# PeerJ rev1: chay lai 16 viec HPO cua dot 1 (loi 03-04/12 vi lien ket anh VisDrone gay, da sua 04/12).
# Cung tham so nhu rev1_queue.sh muc 2, 3, 4. Doi hang doi dot 2 ket thuc roi moi chay.
cd <REPO> || exit 1
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PY=<CONDA_ENVS>/uavcvgm/bin/python
"$PY" -c "import sys, ultralytics, optuna; assert sys.version_info[:2]==(3,11) and ultralytics.__version__=='8.4.67'" || { echo "$(date '+%F %T') LOI MOI TRUONG, khong chay" | tee -a results/rev1/logs/queue.log; exit 1; }
LOG=results/rev1/logs
echo "$(date '+%F %T') HPO LAI DANG CHO DOT 2" | tee -a "$LOG/queue.log"
while pgrep -f 'rev1_queue_dot2\.sh' >/dev/null; do sleep 300; done
for d in data/processed/visdrone/images/train data/processed/visdrone/images/val; do
  g=$(find "$d" -mindepth 1 -maxdepth 1 -xtype l | wc -l)
  if [ "$g" -ne 0 ]; then
    echo "$(date '+%F %T') LOI HPO LAI: $d co $g lien ket gay, khong chay" | tee -a "$LOG/queue.log"
    [ -x "$HOME/brain/_ops/notify.sh" ] && "$HOME/brain/_ops/notify.sh" "PeerJ rev1: HPO lai DUNG, du lieu VisDrone gay" 1 "$LOG/queue.log"
    exit 1
  fi
done
echo "$(date '+%F %T') BAT DAU HPO LAI" | tee -a "$LOG/queue.log"
run() {
  local name="$1"; shift
  echo "$(date '+%F %T') BAT DAU $name" | tee -a "$LOG/queue.log"
  if "$PY" experiments/rev1_run.py "$@" > "$LOG/$name.log" 2>&1; then
    echo "$(date '+%F %T') XONG $name" | tee -a "$LOG/queue.log"
  else
    echo "$(date '+%F %T') LOI $name (xem $LOG/$name.log)" | tee -a "$LOG/queue.log"
  fi
}
for k in 1 2 3; do
  for m in cvgm rs tpe; do run ${m}_f${k}_lai hpo --method $m --fold $k --seed 0; done
done
for s in 0 42 2024; do run tpe_f0s${s}_lai hpo --method tpe --fold 0 --seed $s; done
for n in 50 100; do
  for m in cvgm rs; do run ${m}_n${n}_lai hpo --method $m --fold 0 --seed 0 --n-per-domain $n; done
done
"$PY" experiments/rev1_stats.py > "$LOG/stats_hpo_lai.log" 2>&1
echo "$(date '+%F %T') HPO LAI KET THUC" | tee -a "$LOG/queue.log"
[ -x "$HOME/brain/_ops/notify.sh" ] && "$HOME/brain/_ops/notify.sh" "PeerJ rev1: HPO lai dot 1 xong" 0 results/rev1/tables/rev1_tables.md
