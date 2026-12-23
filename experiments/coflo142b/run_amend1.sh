#!/usr/bin/env bash
# WL142B Amendment 1 chain (worklog 142B, section 4). Waits for the primary chain to end, then: probe of the wrapper at a
# reduced budget (development seed), arm X at full scale under WL142's guard142.py, the amendment report.
# Each step writes <raw>/<step>.log and appends "<step> <exit code> <time>" to <raw>/status; a finished step is not run again.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/experiments/coflo142b"; GUARD="$ROOT/experiments/coflo142/guard142.py"
PRIMARY="${3:-$ROOT/results/coflo142b/primary}"
RAW="${1:-$ROOT/results/coflo142b/amend1}"; PKG="${2:-$ROOT/evaluation/142B}"
PY="${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1
mkdir -p "$RAW" "$RAW/probe"; cd "$ROOT"
echo "waiting for the primary chain $(date '+%F %T')" >> "$RAW/status"
while ! grep -q "^chain end \|^chain stop " "$PRIMARY/status" 2>/dev/null; do sleep 20; done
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
    if [ $code -ne 4 ]; then break; fi
    echo "$name watchdog stop, attempt $attempt $(date '+%F %T')" >> "$RAW/status"
    sleep 120
  done
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  if [ $code -ne 0 ]; then echo "chain stop at $name $(date '+%F %T')" >> "$RAW/status"; exit $code; fi
}
step probe "$PY" "$GUARD" "$RAW/probe.guard.log" 0.9 "$HERE/run_uv_object.py" --arm X --out "$RAW/probe" \
     --per-address 64 --source-launches 1 --source-packets 20 --spp 32 --passes 1 --seeds 142901
step X "$PY" "$GUARD" "$RAW/X.guard.log" 0.9 "$HERE/run_uv_object.py" --arm X --out "$RAW"
step report "$PY" "$HERE/report_amend1.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
