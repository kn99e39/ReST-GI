#!/usr/bin/env bash
# WL116 Stage D (learned ECRO-CARM, two paired seeds). Called by chain116.sh after a QUALIFIED Stage C. Resumable.
set -u
ROOT="$1"; HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"; export PYTHONUTF8=1 OMP_NUM_THREADS=4
STATUS="$ROOT/status.txt"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
grep -q "STAGE C QUALIFIED" "$STATUS" || { say "chainD: Stage C not qualified"; exit 0; }
step testsD "$ROOT/tests/tests116_D.json" "$PY" -B "$HERE/tests116.py" D "$ROOT"
step srcRefs "$ROOT/stageF/refs.done" bash -c "\"$PY\" -B \"$HERE/srcF116.py\" refs \"$ROOT\" && touch \"$ROOT/stageF/refs.done\""
step trainCAM1 "$ROOT/stageD/CAM1/training.json" "$PY" -B "$HERE/train116.py" "$ROOT" CAM1
step trainCAM2 "$ROOT/stageD/CAM2/training.json" "$PY" -B "$HERE/train116.py" "$ROOT" CAM2
say "STAGE D DONE"
