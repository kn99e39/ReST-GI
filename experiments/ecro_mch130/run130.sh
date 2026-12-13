#!/usr/bin/env bash
# WL130 detached chain. Groups run their members as concurrent processes (the stages are host-bound at ~20-30 % GPU with
# ~3-4 GB peak each; development probe 2026-12-14):
#   [A | T] -> [B x4] -> [C x4] -> [D x4] -> [E x4] -> [moved-scene D x4] -> R (resource micro-benchmarks, alone) -> verdict -> package
# Stage exit code 3 = gate not passed (later stages check their own prerequisites); any other non-zero code stops the chain.
# Usage: bash run130.sh [dev]      (dev: MCH130_DEV=1 with protocol130_dev.json, tag $MCH130_DEVTAG or 'pipeline')
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 D01_LOOP_RECORD=0 PYTHONUNBUFFERED=1
if [ "${1:-}" = "dev" ]; then
  export MCH130_DEV=1 MCH130_PROTOCOL="${MCH130_PROTOCOL:-$HERE/protocol/protocol130_dev.json}" MCH130_DEVTAG="${MCH130_DEVTAG:-pipeline}"
  OUT="$REPO/results/mch130/dev/$MCH130_DEVTAG"
else
  OUT="$REPO/results/mch130"
fi
mkdir -p "$OUT/logs"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"
echo "RUNNING start $(date -Is) pid $$" > "$ST"
# group "<label>" "<args 1>" "<args 2>" ...  (each member: stage130.py arguments, space separated)
group() {
  local label="$1"; shift
  echo "$(date -Is) BEGIN group $label: $*" >> "$LOG"
  echo "RUNNING group $label $(date -Is)" > "$ST"
  local pids=() names=()
  for m in "$@"; do
    local lf="$OUT/logs/$(echo "$m" | tr ' ' '_').log"
    ( cd "$HERE" && exec "$PY" $m ) > "$lf" 2>&1 &
    pids+=($!); names+=("$m")
  done
  local fail=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; local rc=$?
    echo "$(date -Is) END rc=$rc ${names[$i]}" >> "$LOG"
    grep -E "G_[A-Z]|not run|Traceback|Error" "$OUT/logs/$(echo "${names[$i]}" | tr ' ' '_').log" | tail -3 >> "$LOG"
    if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then fail=1; fi
  done
  if [ $fail -ne 0 ]; then
    echo "FAILED in group $label $(date -Is)" > "$ST"
    exit 1
  fi
}
group A_T "stage130.py A" "stage130.py T"
group B "stage130.py B SLAB" "stage130.py B PRISM" "stage130.py B SPH" "stage130.py B RSPH"
group C "stage130.py C SLAB" "stage130.py C PRISM" "stage130.py C SPH" "stage130.py C RSPH"
group D "stage130.py D SLAB" "stage130.py D PRISM" "stage130.py D SPH" "stage130.py D RSPH"
group E "stage130.py E PRISM" "stage130.py E SLAB" "stage130.py E SPH" "stage130.py E RSPH"
group DE "stage130.py DE PRISM" "stage130.py DE SLAB" "stage130.py DE SPH" "stage130.py DE RSPH"
group R "stage130.py R"
group V "verdict130.py"
if [ -z "${MCH130_DEV:-}" ]; then group P "package130.py"; fi
echo "DONE $(date -Is)" > "$ST"
