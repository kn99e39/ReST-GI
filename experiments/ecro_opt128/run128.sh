#!/bin/bash
# WL128 primary chain (detached; session-independent). Usage: bash run128.sh [stages...]   default: A BC D E
# Each stage writes results/opt128/<stage>/...; the chain status is appended to results/opt128/chain.status.
set -E
cd "$(dirname "$0")"
PY=../../external/8dna26/.venv-cu128/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1
export D01_LOOP_RECORD=0
OUT=../../results/opt128
[ "$OPT128_DEV" = "1" ] && OUT=../../results/opt128/dev/${OPT128_DEVTAG:-pipeline}
mkdir -p "$OUT/logs"
ST="$OUT/chain.status"
FIX="${OPT128_FIXTURES:-SLAB PRISM SPH RSPH}"
EDITS="${OPT128_EDITS:-PRISM SPH RSPH}"
STAGES="${*:-A BC D E}"

run() {
  local tag; tag=$(echo "$*" | tr ' ' '_')
  echo "$(date '+%F %T') start $*" >> "$ST"
  "$PY" -u stage128.py "$@" >> "$OUT/logs/stage_${tag}.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') end $* rc=$rc" >> "$ST"
  return $rc
}

echo "$(date '+%F %T') chain start pid $$ stages: $STAGES" >> "$ST"
for s in $STAGES; do
  case $s in
    A)  run A || { echo "$(date '+%F %T') STOP: G_A failed or error" >> "$ST"; exit 1; } ;;
    BC) for f in $FIX; do run BC "$f"; done ;;
    D)  for f in $FIX; do [ -f "$OUT/stageBC/$f/stageBC.json" ] && run D "$f"; done ;;
    E)  for f in $EDITS; do run E "$f" && run D "$f" moved; done ;;
  esac
done
echo "$(date '+%F %T') chain DONE" >> "$ST"
if [ "$OPT128_DEV" != "1" ]; then
  # mechanical verdicts (verdict128.py, frozen with the protocol) and the reviewer package (evaluation/128)
  "$PY" -u verdict128.py >> "$OUT/logs/verdict.log" 2>&1; echo "$(date '+%F %T') verdicts rc=$?" >> "$ST"
  "$PY" -u package128.py >> "$OUT/logs/package.log" 2>&1; echo "$(date '+%F %T') package rc=$?" >> "$ST"
fi
