#!/usr/bin/env bash
# WL116 Stage B (called by chain116.sh). Usage: bash chainB116.sh <run_root>. Resumable.
set -u
ROOT="$1"; HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"; export PYTHONUTF8=1 OMP_NUM_THREADS=4
STATUS="$ROOT/status.txt"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
"$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['PROCEED'] else 3)" "$ROOT/analysis/stageA_decision.json"
rc=$?
if [ $rc -eq 3 ]; then
  say "STOP STAGE_A_NOT_ADEQUATE: $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ('JOINT_ADEQUATE','FORM_ADEQUATE','mechanism_if_not_adequate','need_all_pass')}, d['summary']['J16_8']['all_pass'], d['summary']['CARA8']['all_pass'])" "$ROOT/analysis/stageA_decision.json")"
  exit 0
fi
[ $rc -ne 0 ] && fail "stageA decision unreadable"
say "STAGE B START"
step probesB "$ROOT/stageB/probes.done" bash -c "\"$PY\" -B \"$HERE/stageB116.py\" probes \"$ROOT\" && touch \"$ROOT/stageB/probes.done\""
# streams (GPU) and tensor analysis (CPU) concurrently
( step tensorB "$ROOT/analysis/stageB_tensor.json" "$PY" -B "$HERE/stageB116.py" tensor "$ROOT" ) &
TP=$!
step streamsB "$ROOT/stageB/streams.done" bash -c "\"$PY\" -B \"$HERE/stageB116.py\" streams \"$ROOT\" && touch \"$ROOT/stageB/streams.done\""
wait $TP || fail tensorB
[ -e "$ROOT/analysis/stageB_tensor.json" ] || fail "tensorB output missing"
step analyzeB "$ROOT/analysis/stageB_decision.json" "$PY" -B "$HERE/analyzeB116.py" "$ROOT"
SEL=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['SELECTED'])" "$ROOT/analysis/stageB_decision.json")
if [ "$SEL" = "None" ]; then say "STOP STOP_COMPRESSION_INADEQUATE (no ladder rung satisfies s1-s5)"; exit 0; fi
# freeze the mechanical selection (committed before any Stage C independent evidence)
if [ "$(basename "$ROOT")" = "primary" ] && [ ! -e "$HERE/protocol/stageB_selection.json" ]; then
  cp "$ROOT/analysis/stageB_decision.json" "$HERE/protocol/stageB_selection.json"
  git -C "$REPO" add "experiments/ecro_sa116/protocol/stageB_selection.json" && \
  git -C "$REPO" commit -q -m "${WL116_TAG:-WL116} Stage B mechanical selection: $SEL (frozen rule s1-s5 on SELECTION; recorded by the chain before any Stage C independent evidence)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || fail "selection commit"
fi
say "STAGE B SELECTED $SEL"
