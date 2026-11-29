#!/usr/bin/env bash
# WL111A owner-requested addition (2026-11-30): WL110 S0 H1 / H2 camera-cache correction (wl110fix_r111a.py).
# RTX 3080 Ti (owner), one process, guard_r111a --idle-file, CUDA OOM retried after 120 s up to 3 times. Smoke first.
set -eu -o pipefail
R=$HOME/rest_sss101a
L=$R/experiments/ecro_recon111a/lab70
O=$R/results/ecro_recon111a
IN=$O/wl110_evidence_in
GTI=GPU-746555dc-08d4-ae98-4ba9-cc74672b34e1
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$O/logs"
st() { printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$O/chainW.state"; }
step() { local name=$1 k rc; shift
  for k in 1 2 3 4; do
    echo "$name rtx3080ti" >> "$O/devices.txt"
    rc=0
    "$py" "$R/experiments/ecro_recon111a/guard_r111a.py" --name "recon111a_$name" --log "$O/logs/guard_$name.jsonl" \
      --free 120 --poll 2 --container "recon111a_$name" --gpu-uuid "$GTI" --idle-file "$O/gpumon_ti.json" -- \
      env WL111A_GPU=$GTI "$L/run_r111a.sh" "$name" "$@" > "$O/logs/$name.log" 2>&1 || rc=$?
    (( rc == 0 )) && return 0
    if grep -qE "OutOfMemoryError|CUDA out of memory|out of memory" "$O/logs/$name.log" && (( k < 4 )); then
      cp "$O/logs/$name.log" "$O/logs/${name}_oom$k.log"; st "OOM in $name ($k); retry in 120 s"; sleep 120
    else st "FAILED $name rc=$rc"; return 1; fi
  done; }
run() { local rc=0; st "RUNNING $1"; step "$@" || rc=$?; (( rc == 0 )) && st "DONE $1"; return $rc; }
st "START"
[[ -f $O/wl110fix_smoke/check.json ]] || { run W_smoke wl110fix_r111a.py "$O/wl110fix_smoke" "$IN" --smoke; st "SMOKE COMPLETE"; }
run W_fix wl110fix_r111a.py "$O/wl110fix" "$IN"
st "COMPLETE"
