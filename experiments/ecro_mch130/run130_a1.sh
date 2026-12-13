#!/usr/bin/env bash
# WL130 Amendment 1 continuation chain (primary only). Stages A, T, B and C of the primary chain (run130.sh) are complete
# and are not rerun. Stage D and moved-scene D run one fixture at a time: Mitsuba / Dr.Jit rendering in four concurrent
# processes stalled (no Stage D view completed in 51 min against ~1.5 min per view single-process in WL128).
# Stage E keeps four concurrent processes (host-bound composition, as Stages B / C).
#   [D x1 each] -> [E x4] -> [moved-scene D x1 each] -> R -> verdict -> package
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 D01_LOOP_RECORD=0 PYTHONUNBUFFERED=1
OUT="$REPO/results/mch130"
mkdir -p "$OUT/logs"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"
echo "RUNNING start (Amendment 1 continuation) $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN Amendment 1 continuation from Stage D (pid $$)" >> "$LOG"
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
group D_SLAB "stage130.py D SLAB"
group D_PRISM "stage130.py D PRISM"
group D_SPH "stage130.py D SPH"
group D_RSPH "stage130.py D RSPH"
group E "stage130.py E PRISM" "stage130.py E SLAB" "stage130.py E SPH" "stage130.py E RSPH"
group DE_PRISM "stage130.py DE PRISM"
group DE_SLAB "stage130.py DE SLAB"
group DE_SPH "stage130.py DE SPH"
group DE_RSPH "stage130.py DE RSPH"
group R "stage130.py R"
group V "verdict130.py"
group P "package130.py"
echo "DONE $(date -Is)" > "$ST"
