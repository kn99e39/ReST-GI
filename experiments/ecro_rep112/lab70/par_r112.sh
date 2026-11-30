#!/usr/bin/env bash
# WL112 quality in two concurrent workers on the RTX 3080 Ti (owner decision 2026-11-30: the single quality process was
# CPU-bound with the GPU at 1-14 %), disjoint --only key lists, REP112_METRIC_THREADS metric threads each; then the
# analysis. No guard (the second worker would wait for the first); occupancy is recorded by gpumon as before.
# usage: par_r112.sh STATE "KEYS_W1" "KEYS_W2"
set -u
R=$HOME/rest_sss101a
L=$R/experiments/ecro_rep112/lab70
O=$R/results/ecro_rep112
GTI=GPU-746555dc-08d4-ae98-4ba9-cc74672b34e1
S=$O/$1.state
st() { printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$S"; }
st "START (parallel quality, 2 workers, metric threads ${REP112_METRIC_THREADS:=6})"
pids=()
for w in 1 2; do
  keys=$2; [ $w = 2 ] && keys=$3
  echo "quality_w$w rtx3080ti" >> "$O/devices.txt"
  st "RUNNING quality_w$w: $keys"
  WL111A_GPU=$GTI REP112_WORKER=w$w REP112_METRIC_THREADS=$REP112_METRIC_THREADS \
    "$L/run_r112.sh" "quality_w$w" evalF_r112.py --only $keys > "$O/logs/quality_w$w.log" 2>&1 &
  pids+=($!)
  sleep 20
done
rc=0
for i in 0 1; do
  if wait "${pids[$i]}"; then st "DONE quality_w$((i + 1))"; else st "FAILED quality_w$((i + 1))"; rc=1; fi
done
(( rc == 0 )) || exit 1
st "RUNNING analysis"
if WL111A_GPU=$GTI "$L/run_r112.sh" analysis analyzeF_r112.py > "$O/logs/analysis.log" 2>&1; then st "DONE analysis"; st "COMPLETE"
else st "FAILED analysis"; exit 1; fi
