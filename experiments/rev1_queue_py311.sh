#!/usr/bin/env bash
# PeerJ rev1: chay lai dot 2 va HPO lai bang Python uavcvgm (05/12/2026).
# Danh sach viec giu nguyen nhu rev1_queue_dot2.sh (50f5fc7) va rev1_queue_hpo_lai.sh (2e5b789).
cd <REPO> || exit 1
bash experiments/rev1_queue_dot2_py311.sh
bash experiments/rev1_queue_hpo_lai_py311.sh
