#!/usr/bin/env bash
# WL142B Amendment 3 chain (worklog 142B, section 17): a check at a reduced budget, then run_exposure.py for arm C and arm U,
# one GPU process at a time under WL142's guard142.py, then the report. A finished step is not run again.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/experiments/coflo142b"; GUARD="$ROOT/experiments/coflo142/guard142.py"
RAW="${1:-$ROOT/results/coflo142b/amend3}"; PKG="${2:-$ROOT/evaluation/142B}"
PY="${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1
mkdir -p "$RAW" "$RAW/check"; cd "$ROOT"
git rev-parse HEAD > "$RAW/revision.txt"; git status --porcelain >> "$RAW/revision.txt"
echo "chain start $(date '+%F %T') revision $(git rev-parse HEAD)" >> "$RAW/status"
step() {
  local name="$1"; shift
  if grep -q "^$name 0 " "$RAW/status" 2>/dev/null; then return 0; fi
  echo "$name start $(date '+%F %T')" >> "$RAW/status"
  local code=0 attempt
  for attempt in 1 2 3; do
    "$@" > "$RAW/$name.log" 2>&1
    code=$?
    if [ $code -ne 4 ]; then break; fi
    echo "$name watchdog stop, attempt $attempt $(date '+%F %T')" >> "$RAW/status"
    sleep 60
  done
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  if [ $code -ne 0 ]; then echo "chain stop at $name $(date '+%F %T')" >> "$RAW/status"; exit $code; fi
}
step check "$PY" "$GUARD" "$RAW/check.guard.log" 0.9 "$HERE/run_exposure.py" --arm C --out "$RAW/check" --per-address 64 --source-launches 1 --source-packets 20 --seeds 142901
step C "$PY" "$GUARD" "$RAW/C.guard.log" 0.9 "$HERE/run_exposure.py" --arm C --out "$RAW"
step U "$PY" "$GUARD" "$RAW/U.guard.log" 0.9 "$HERE/run_exposure.py" --arm U --out "$RAW"
step report "$PY" "$HERE/report_amend3.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
