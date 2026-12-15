#!/usr/bin/env bash
# PeerJ CS cs-143686, ban sua 1, DOT 1. Chay trong tmux, tu thu muc goc du an.
# Moi viec ghi log rieng. Viec da co ket qua thi tu bo qua, nen chay lai an toan.
cd <REPO> || exit 1
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
LOG=results/rev1/logs
mkdir -p "$LOG"

run() {
  local name="$1"; shift
  echo "$(date '+%F %T') BAT DAU $name" | tee -a "$LOG/queue.log"
  if python experiments/rev1_run.py "$@" > "$LOG/$name.log" 2>&1; then
    echo "$(date '+%F %T') XONG $name" | tee -a "$LOG/queue.log"
  else
    echo "$(date '+%F %T') LOI $name (xem $LOG/$name.log)" | tee -a "$LOG/queue.log"
  fi
}

# 1. Viec re (chi suy luan hoac huan luyen tren vai tram anh), khoang 3 gio
for k in 1 2 3; do
  run zs_f$k evalonly --method zero_shot --fold $k --seed 0
  run fa_f$k evalonly --method fixed_aug --fold $k --seed 0
done
for u in "0 0" "0 42" "0 2024" "1 0" "2 0" "3 0"; do
  read -r f s <<< "$u"
  for m in val200 testtime; do run bn_${m}_f${f}s${s} bn --mode $m --fold $f --seed $s; done
  for m in full_short freeze_backbone head_only; do run ft_${m}_f${f}s${s} ft --mode $m --fold $f --seed $s; done
done

# 2. HPO va E3 goc tren 3 fold moi, khoang 38 gio
for k in 1 2 3; do
  for m in cvgm rs tpe; do run ${m}_f$k hpo --method $m --fold $k --seed 0; done
  run e3_f$k ft --mode e3 --fold $k --seed 0
done

# 3. TPE dung 8 tham so tren fold 0, khoang 10 gio
for s in 0 42 2024; do run tpe_f0s$s hpo --method tpe --fold 0 --seed $s; done

# 4. Ngan sach 50 va 100 anh moi mien, fold 0, khoang 13 gio
for n in 50 100; do
  for m in cvgm rs; do run ${m}_n$n hpo --method $m --fold 0 --seed 0 --n-per-domain $n; done
done

python experiments/rev1_stats.py > "$LOG/stats.log" 2>&1
echo "$(date '+%F %T') DOT 1 KET THUC" | tee -a "$LOG/queue.log"
if [ -x "$HOME/brain/_ops/notify.sh" ]; then
  "$HOME/brain/_ops/notify.sh" "PeerJ rev1: dot 1 xong" 0 results/rev1/tables/rev1_tables.md
fi
