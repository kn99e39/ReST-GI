#!/usr/bin/env bash
# WL112 generic step chain: RTX 3080 Ti (owner), one process at a time, guard_r111a --idle-file, CUDA OOM retried after
# 120 s up to 3 times. usage: chain_r112.sh STATE_NAME "STEP_NAME SCRIPT ARGS..." ...   (each quoted step runs in order;
# a step whose name starts with smoke_ failing stops the chain)
set -eu -o pipefail
R=$HOME/rest_sss101a
L=$R/experiments/ecro_rep112/lab70
O=$R/results/ecro_rep112
GTI=GPU-746555dc-08d4-ae98-4ba9-cc74672b34e1
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$O/logs"
S=$O/$1.state; shift
st() { printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$S"; }
step() { local name=$1 k rc; shift
  for k in 1 2 3 4; do
    echo "$name rtx3080ti" >> "$O/devices.txt"
    rc=0
    "$py" "$R/experiments/ecro_recon111a/guard_r111a.py" --name "rep112_$name" --log "$O/logs/guard_$name.jsonl" \
      --free 120 --poll 2 --container "rep112_$name" --gpu-uuid "$GTI" --idle-file "$R/results/ecro_recon111a/gpumon_ti.json" -- \
      env WL111A_GPU=$GTI "$L/run_r112.sh" "$name" "$@" > "$O/logs/$name.log" 2>&1 || rc=$?
    (( rc == 0 )) && return 0
    if grep -qE "OutOfMemoryError|CUDA out of memory|out of memory" "$O/logs/$name.log" && (( k < 4 )); then
      cp "$O/logs/$name.log" "$O/logs/${name}_oom$k.log"; st "OOM in $name ($k); retry in 120 s"; sleep 120
    else st "FAILED $name rc=$rc"; return 1; fi
  done; }
st "START"
for spec in "$@"; do
  read -r -a parts <<< "$spec"
  st "RUNNING ${parts[0]}"
  step "${parts[@]}" || exit 1
  st "DONE ${parts[0]}"
done
st "COMPLETE"
