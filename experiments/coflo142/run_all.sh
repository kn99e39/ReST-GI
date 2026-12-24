#!/usr/bin/env bash
# WL142 primary chain (protocol: worklog 142, section 4). One GPU process at a time; the GPU steps run under guard142.py.
# Each step writes <raw>/<step>.log and appends "<step> <exit code> <time>" to <raw>/status; a finished step is not run again.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/experiments/coflo142"
RAW="${1:-$ROOT/results/coflo142/primary}"; PKG="${2:-$ROOT/evaluation/142}"
PY="${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1
mkdir -p "$RAW"; cd "$ROOT"
git rev-parse HEAD > "$RAW/revision.txt"; git status --porcelain >> "$RAW/revision.txt"
echo "chain start $(date '+%F %T') revision $(git rev-parse HEAD)" >> "$RAW/status"
step() {
  local name="$1"; shift
  if grep -q "^$name 0 " "$RAW/status" 2>/dev/null; then return 0; fi
  echo "$name start $(date '+%F %T')" >> "$RAW/status"
  local code=0 attempt
  for attempt in 1 2 3 4 5; do
    "$@" > "$RAW/$name.log" 2>&1
    code=$?
    # exit code 4: the guard's watchdog ended the process because the machine was short of memory; wait and run the step again
    if [ $code -ne 4 ]; then break; fi
    echo "$name watchdog stop, attempt $attempt $(date '+%F %T')" >> "$RAW/status"
    sleep 120
  done
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  if [ $code -ne 0 ]; then echo "chain stop at $name $(date '+%F %T')" >> "$RAW/status"; exit $code; fi
}
step T_tests "$PY" "$HERE/run_regression.py" --out "$RAW/regression"
step E0_control "$PY" "$HERE/control142.py" --source "$ROOT/results/coflo141/primary/transport" --out "$RAW"
step E0b_canonical "$PY" "$HERE/guard142.py" "$RAW/E0b_canonical.guard.log" 0.9 "$HERE/run_canonical.py" --out "$RAW"
step E1_P "$PY" "$HERE/guard142.py" "$RAW/E1_P.guard.log" 0.9 "$HERE/run_edit.py" --arm P --out "$RAW"
step E1_C "$PY" "$HERE/guard142.py" "$RAW/E1_C.guard.log" 0.9 "$HERE/run_edit.py" --arm C --out "$RAW"
step analyze "$PY" "$HERE/analyze142.py" --raw "$RAW" --out "$RAW"
step report "$PY" "$HERE/report142.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
