#!/bin/bash
# WL122 Stage B chain (one detached chain on the local RTX 5080, Git Bash): hash check, Stage B tests, held-out Stage B job,
# analysis, figures. Resumable (the job skips finished light files). Usage: chainb122.sh <run root (the Stage A run root)>
set -E -o pipefail
ROOT=${1:?run root}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PY=${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}
export PYTHONUTF8=1
mkdir -p "$ROOT/B"
mkdir "$ROOT/chainB.lockdir" 2>/dev/null || { echo "chain already running"; exit 1; }
ST="$ROOT/chainB.status"
cleanup() { rmdir "$ROOT/chainB.lockdir" 2>/dev/null; }
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"; cleanup' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; cleanup; exit 2' INT TERM HUP
echo "START $(date '+%F %T') pid $$" >> "$ST"
"$PY" -u make_protocolb122.py check > "$ROOT/protocolB_check.log" 2>&1 || { echo "HASH_MISMATCH" >> "$ST"; cleanup; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
if [ ! -f "$ROOT/testsB.json" ]; then step tests; "$PY" -u testb122.py "$ROOT/testsB.json" > "$ROOT/testsB.log" 2>&1; fi
"$PY" - "$ROOT/testsB.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; cleanup; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); print('all_ok', t.get('all_ok')); sys.exit(0 if t.get('all_ok') else 1)
EOF
step heldoutB; "$PY" -u stageb122.py "$ROOT/B" heldout 0 1.0 > "$ROOT/B_heldout.log" 2>&1
step analyzeB; "$PY" -u analyzeb122.py run="$ROOT" > "$ROOT/analyzeB.log" 2>&1
if [ -f figb122.py ]; then step figsB; "$PY" -u figb122.py run="$ROOT" > "$ROOT/figB.log" 2>&1 || echo "FIG_FAILED $(date +%T)" >> "$ST"; fi
echo "DONE $(date '+%F %T')" >> "$ST"
cleanup
