#!/usr/bin/env bash
# WL129A primary evidence chain (protocol cq129a_v1, frozen). LabServer69, detached:
#   setsid nohup ./chain129a.sh > logs/chain129a.out 2>&1 < /dev/null &
# Three lanes in parallel (bmw | lr3 | H1 H2 H3 R1); each lane runs eval129a.py then repro129a.py three times per case
# (independent processes); analyze129a.py at the end. GPU utilisation is sampled to logs/chain129a_gpu.csv.
set -Eeuo pipefail
w="$HOME/rest_cq129a"; cd "$w"; d="$w/results/primary"; mkdir -p "$d" "$w/logs"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# GPU coordination with the TransGI jobs on this machine: hold their admission lock for the chain's duration (running TransGI jobs
# continue; new ones wait for the lock). The lock is released when this shell exits.
exec {LK}>/tmp/transgi_admit.lock
echo "WAITING_LOCK $$ $(date -u +%FT%TZ)" > logs/chain129a.status
flock "$LK"
echo "RUNNING $$ $(date -u +%FT%TZ)" > logs/chain129a.status
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > logs/chain129a_gpu.csv 2>/dev/null &
smi=$!
lane() {
  for c in "$@"; do
    ./run129a.sh "ev_$c" eval129a.py "$d" "$c"
    for k in 0 1 2; do ./run129a.sh "rp_${c}_$k" repro129a.py "$d/repro_${c}_$k.json" "$c"; done
  done
}
lane bmw & p1=$!
lane lr3 & p2=$!
lane H1 H2 H3 R1 & p3=$!
wait $p1 $p2 $p3
./run129a.sh analyze analyze129a.py "$d" "$HOME/rest_apf129/results" "$d/analysis.json"
kill $smi 2>/dev/null || true
fail=$(grep -l FAILED logs/ev_*.status logs/rp_*.status logs/analyze.status 2>/dev/null | wc -l)
echo "DONE failed_steps=$fail $(date -u +%FT%TZ)" > logs/chain129a.status
