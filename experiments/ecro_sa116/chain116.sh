#!/usr/bin/env bash
# WL116 master chain (protocol sa116.json). Usage: bash chain116.sh <run_root>    (resumable: completed steps are skipped)
# Stages run with absolute script paths; GPU work sequential unless a stage script itself declares a measured concurrent pair.
# Later-stage scripts (chainB116.sh, chainC116.sh, ...) are written while earlier stages run; the chain waits for each to be COMMITTED
# (git ls-files) before running it, and logs the wait. No manual approval file exists between stages.
set -u
mkdir -p "$1" && ROOT="$(cd "$1" && (pwd -W 2>/dev/null || pwd))"
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1 OMP_NUM_THREADS=4
STATUS="$ROOT/status.txt"; mkdir -p "$ROOT/logs"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
say "CHAIN START commit=$(git -C "$REPO" rev-parse HEAD)"
# GPU telemetry (5 s) for the whole run
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$ROOT/logs/gpu_util.csv" 2>/dev/null; sleep 5; done ) &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT
step() {  # name marker cmd...
  local name=$1 marker=$2; shift 2
  [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"
  say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"
}
# ---------------- Stage A
step testsA "$ROOT/tests/tests116_A.json" "$PY" -B "$HERE/tests116.py" A "$ROOT"
step conA "$ROOT/stageA/conA.done" bash -c "\"$PY\" -B \"$HERE/stageA116.py\" con \"$ROOT\" && touch \"$ROOT/stageA/conA.done\""
step captureA "$ROOT/stageA/captureA.done" bash -c "\"$PY\" -B \"$HERE/stageA116.py\" capture \"$ROOT\" && touch \"$ROOT/stageA/captureA.done\""
step streamsA "$ROOT/stageA/streamsA.done" bash -c "\"$PY\" -B \"$HERE/stageA116.py\" streams \"$ROOT\" && touch \"$ROOT/stageA/streamsA.done\""
step analyzeA "$ROOT/analysis/stageA_decision.json" "$PY" -B "$HERE/analyzeA116.py" "$ROOT"
say "STAGE A DONE"
# ---------------- later stages: wait for their committed chain scripts
for nxt in chainB116.sh chainC116.sh chainD116.sh chainE116.sh; do
  t0=$(date +%s)
  until git -C "$REPO" ls-files --error-unmatch "experiments/ecro_sa116/$nxt" >/dev/null 2>&1; do sleep 60; done
  w=$(( $(date +%s) - t0 )); [ $w -gt 60 ] && say "waited ${w}s for committed $nxt (code written during the run)"
  bash "$HERE/$nxt" "$ROOT" || fail "$nxt"
  grep -q "^.\{19\} STOP" "$STATUS" && { say "CHAIN END (stop condition recorded)"; exit 0; }
done
say "CHAIN COMPLETE"
