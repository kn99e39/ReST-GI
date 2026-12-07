#!/bin/bash
# WL122 Stage A primary chain (one detached chain on the local RTX 5080, Git Bash): code / protocol hash check, contract tests,
# held-out and fixture object jobs, analysis, figures. Resumable: every object job skips finished light files.
# Usage: chain122.sh <run root> [SCALE]
set -E -o pipefail
ROOT=${1:?run root}; SCALE=${2:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PY=${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}
export PYTHONUTF8=1
mkdir -p "$ROOT"
mkdir "$ROOT/chain.lockdir" 2>/dev/null || { echo "chain already running (remove $ROOT/chain.lockdir if stale)"; exit 1; }
ST="$ROOT/chain.status"
cleanup() { rmdir "$ROOT/chain.lockdir" 2>/dev/null; }
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"; cleanup' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; cleanup; exit 2' INT TERM HUP
echo "START $(date '+%F %T') SCALE=$SCALE pid $$" >> "$ST"
"$PY" -u make_protocol122.py check > "$ROOT/protocol_check.log" 2>&1 || { echo "HASH_MISMATCH" >> "$ST"; cleanup; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
mkdir -p "$ROOT/tests"
if [ ! -f "$ROOT/tests/tests.json" ]; then
  step tests; "$PY" -u test122.py "$ROOT/tests/tests.json" > "$ROOT/tests.log" 2>&1
fi
"$PY" - "$ROOT/tests/tests.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; cleanup; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); print('all_ok', t.get('all_ok')); sys.exit(0 if t.get('all_ok') else 1)
EOF
for o in S LZ O; do step "heldout $o"; "$PY" -u jobs122.py object $o heldout "$ROOT/obj" $SCALE > "$ROOT/obj_heldout_$o.log" 2>&1; done
for o in S LZ O; do step "fixture $o"; "$PY" -u jobs122.py object $o fixture "$ROOT/obj" $SCALE > "$ROOT/obj_fixture_$o.log" 2>&1; done
step analyze; "$PY" -u analyze122.py run="$ROOT" > "$ROOT/analyze.log" 2>&1
if [ -f fig122.py ]; then step figs; "$PY" -u fig122.py run="$ROOT" > "$ROOT/fig.log" 2>&1 || echo "FIG_FAILED $(date +%T)" >> "$ST"; fi
echo "DONE $(date '+%F %T')" >> "$ST"
cleanup
