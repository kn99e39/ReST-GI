#!/usr/bin/env bash
# WL143 primary chain (protocol: worklog 143, section 3). One GPU process at a time, under the WL142 guard.
# Each step writes <raw>/<step>.log and appends "<step> <exit code> <time>" to <raw>/status; a finished step is not run again.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/experiments/coflo143"; GUARD="$ROOT/experiments/coflo142/guard142.py"
RAW="${1:-$ROOT/results/coflo143/primary}"; PKG="${2:-$ROOT/evaluation/143}"
PY="${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}"
GEN="${GEN:-$ROOT/../ReST-GI/results/coflo139/phase_c/area_generator_final.pt}"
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
    if [ $code -ne 4 ]; then break; fi                # 4: the guard's watchdog ended the process (machine short of memory)
    echo "$name watchdog stop, attempt $attempt $(date '+%F %T')" >> "$RAW/status"
    sleep 120
  done
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  if [ $code -ne 0 ]; then echo "chain stop at $name $(date '+%F %T')" >> "$RAW/status"; exit $code; fi
}
step A_P "$PY" "$GUARD" "$RAW/A_P.guard.log" 0.9 "$HERE/run_audit.py" --arm P --out "$RAW" --generator "$GEN"
step A_C "$PY" "$GUARD" "$RAW/A_C.guard.log" 0.9 "$HERE/run_audit.py" --arm C --out "$RAW" --generator "$GEN"
step report "$PY" "$HERE/report143.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
