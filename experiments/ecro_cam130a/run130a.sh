#!/usr/bin/env bash
# WL130A primary chain (protocol cam130a_v1). One GPU process at a time (Mitsuba / Dr.Jit renders are never concurrent: WL130
# Amendment 1 lesson). tests -> maps (every scene) -> render (every scene) -> resource -> analysis -> verdict.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 D01_LOOP_RECORD=0 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
OUT="$REPO/results/cam130a"
mkdir -p "$OUT/logs"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"
echo "RUNNING start $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN WL130A primary chain (pid $$)" >> "$LOG"
step() {
  local label="$1"; shift
  local lf="$OUT/logs/$label.log"
  echo "$(date -Is) BEGIN $label: $*" >> "$LOG"
  echo "RUNNING $label $(date -Is)" > "$ST"
  ( cd "$HERE" && exec "$PY" "$@" ) > "$lf" 2>&1
  local rc=$?
  echo "$(date -Is) END rc=$rc $label" >> "$LOG"
  grep -E "Traceback|Error" "$lf" | grep -v "jit_shutdown" | tail -3 >> "$LOG"
  if [ $rc -ne 0 ]; then
    echo "FAILED $label $(date -Is)" > "$ST"
    exit 1
  fi
}
SCENES="A_SPH A_RSPH A_SLAB A_PRISM B_SPH B_RSPH C1_RGB C2_TSPH C3_CCHK C4_RTSPH E1_COL E2_MOV E3_L1 E3_L2 E3_MIX E4_TSPH2"
step tests stage130a.py tests
for s in $SCENES; do step "maps_$s" stage130a.py maps "$s"; done
for s in $SCENES; do step "render_$s" stage130a.py render "$s"; done
step resource stage130a.py resource
step analysis eval130a.py
step verdict verdict130a.py
echo "DONE $(date -Is)" > "$ST"
echo "$(date -Is) DONE" >> "$LOG"
