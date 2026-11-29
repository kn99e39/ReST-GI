#!/usr/bin/env bash
# WL116 Stages E / F / H. Called by chain116.sh after Stage D. Resumable.
set -u
ROOT="$1"; HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"; export PYTHONUTF8=1 OMP_NUM_THREADS=4
STATUS="$ROOT/status.txt"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
grep -q "STAGE D DONE" "$STATUS" || { say "chainE: Stage D not done"; exit 0; }
step streamsE "$ROOT/stageE/streams.done" bash -c "\"$PY\" -B \"$HERE/evalE116.py\" streams \"$ROOT\" && touch \"$ROOT/stageE/streams.done\""
step rebuildE "$ROOT/stageE/rebuild_check.json" "$PY" -B "$HERE/evalE116.py" rebuild "$ROOT"
step srcTables "$ROOT/analysis/source_response.json" "$PY" -B "$HERE/srcF116.py" tables "$ROOT"
step analyzeE "$ROOT/analysis/decision_final.json" "$PY" -B "$HERE/analyzeE116.py" "$ROOT"
step cost "$ROOT/analysis/cost.json" "$PY" -B "$HERE/cost116.py" "$ROOT"
say "STAGE E/F/H DONE: $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['H3_verdict'], d['MANDATORY_SSS_GATE'])" "$ROOT/analysis/decision_final.json")"
