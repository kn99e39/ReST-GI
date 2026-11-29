#!/usr/bin/env bash
# WL116 Stage C (+ the D116 data generation in a parallel GPU branch). Called by chain116.sh. Resumable.
set -u
ROOT="$1"; HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"; export PYTHONUTF8=1 OMP_NUM_THREADS=4
STATUS="$ROOT/status.txt"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
grep -q "STAGE B SELECTED" "$STATUS" || { say "chainC: no Stage B selection recorded"; exit 0; }
[ -e "$HERE/protocol/stageB_selection.json" ] || [ "$(basename "$ROOT")" != "primary" ] || fail "selection file not committed"
say "STAGE C START (D116 data generation in a parallel GPU branch: 3.8 GB launch groups)"
data() {
  for sp in "val 0 16" "train 0 192"; do set -- $sp
    [ -e "$ROOT/stageD/d116/$1/done_$2_$3" ] && continue
    "$PY" -B "$HERE/data116.py" "$ROOT" $1 $2 $3 >> "$ROOT/logs/data116.log" 2>&1 || return 1
  done
}
( data && say "D116 data done" || say "FAILED D116 data" ) &
DP=$!
step refsC "$ROOT/refs/ref_manifest.json" "$PY" -B "$HERE/stageC116.py" refs "$ROOT"
step denseC "$ROOT/stageC/dense.done" bash -c "\"$PY\" -B \"$HERE/stageC116.py\" dense \"$ROOT\" && touch \"$ROOT/stageC/dense.done\""
step conC "$ROOT/stageC/con.done" bash -c "\"$PY\" -B \"$HERE/stageC116.py\" con \"$ROOT\" && touch \"$ROOT/stageC/con.done\""
step probesC "$ROOT/stageC/probes.done" bash -c "\"$PY\" -B \"$HERE/stageC116.py\" probes \"$ROOT\" && touch \"$ROOT/stageC/probes.done\""
step streamsC "$ROOT/stageC/streams.done" bash -c "\"$PY\" -B \"$HERE/stageC116.py\" streams \"$ROOT\" && touch \"$ROOT/stageC/streams.done\""
step analyzeC "$ROOT/analysis/stageC_decision.json" "$PY" -B "$HERE/analyzeC116.py" "$ROOT"
wait $DP
grep -q "FAILED D116 data" "$STATUS" && fail "D116 data"
Q=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['QUALIFIED'])" "$ROOT/analysis/stageC_decision.json")
if [ "$Q" != "True" ]; then say "STOP STAGE_C_NOT_QUALIFIED: $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['rules'], d['full_gate_views'])" "$ROOT/analysis/stageC_decision.json")"; exit 0; fi
say "STAGE C QUALIFIED"
