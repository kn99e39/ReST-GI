#!/usr/bin/env bash
# WL142B, after the primary run: the kept records that differ (diagnose_kept.py), for the cases named below.
# Waits for the primary chain to end. A small check of the script runs first.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/experiments/coflo142b"; GUARD="$ROOT/experiments/coflo142/guard142.py"
WAIT="${2:-$ROOT/results/coflo142b/primary}"; RAW="${1:-$ROOT/results/coflo142b/diag1}"
PY="${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1
CASES="${CASES:-C:142002:nudge C:142002:far}"
mkdir -p "$RAW" "$RAW/check"; cd "$ROOT"
echo "waiting $(date '+%F %T')" >> "$RAW/status"
while ! grep -q "^chain end \|^chain stop " "$WAIT/status" 2>/dev/null; do sleep 20; done
echo "chain start $(date '+%F %T') revision $(git rev-parse HEAD)" >> "$RAW/status"
step() {
  local name="$1"; shift
  if grep -q "^$name 0 " "$RAW/status" 2>/dev/null; then return 0; fi
  echo "$name start $(date '+%F %T')" >> "$RAW/status"
  "$@" > "$RAW/$name.log" 2>&1
  local code=$?
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  if [ $code -ne 0 ]; then echo "chain stop at $name $(date '+%F %T')" >> "$RAW/status"; exit $code; fi
}
step check "$PY" "$GUARD" "$RAW/check.guard.log" 0.9 "$HERE/diagnose_kept.py" --arm C --seed 142901 --edit nudge --per-address 8 --rows 1000 --out "$RAW/check"
for case in $CASES; do
  IFS=: read -r arm seed edit <<< "$case"
  step "kept_${arm}_${seed}_${edit}" "$PY" "$GUARD" "$RAW/kept_${arm}_${seed}_${edit}.guard.log" 0.9 "$HERE/diagnose_kept.py" --arm "$arm" --seed "$seed" --edit "$edit" --out "$RAW"
done
echo "chain end $(date '+%F %T')" >> "$RAW/status"
