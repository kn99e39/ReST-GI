#!/bin/bash
# WL123A Stage C chain (one detached chain on the local RTX 5080, Git Bash): code / protocol hash check, focused tests on the development
# workloads (DEVROOT, development seeds), the Stage C functional-term probe passes, the non-negativity jobs (NPAR concurrent processes), analysis.
# Resumable: every job skips finished outputs.
# Usage: chainC123a.sh <run root> <development root> [NPAR]
set -E -o pipefail
ROOT=${1:?run root}; DEVROOT=${2:?development root}; NPAR=${3:-4}
ROOT=$(cd "$ROOT" && pwd) || exit 1; DEVROOT=$(cd "$DEVROOT" && pwd) || exit 1
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PY=${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}
export PYTHONUTF8=1 D01_LOOP_RECORD=0
unset SI123A_DEV
mkdir -p "$ROOT/C" "$ROOT/logsC"
mkdir "$ROOT/chainC.lockdir" 2>/dev/null || { echo "chain already running (remove $ROOT/chainC.lockdir if stale)"; exit 1; }
ST="$ROOT/chainC.status"
FAILS="$ROOT/logsC/probe_failures.$$"
: > "$FAILS"
cleanup() { rmdir "$ROOT/chainC.lockdir" 2>/dev/null; }
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"; cleanup; exit 1' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; cleanup; exit 2' INT TERM HUP
echo "START $(date '+%F %T') NPAR=$NPAR pid $$" >> "$ST"
"$PY" -u make_protocolC123a.py check > "$ROOT/logsC/protocol_check.log" 2>&1 || { echo "HASH_MISMATCH" >> "$ST"; cleanup; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
[ -d "$ROOT/wl119a" ] && [ -d "$DEVROOT/wl119a" ] && [ -d "$ROOT/lens_cache" ] && [ -d "$DEVROOT/lens_cache" ] || { echo "STOP no wl119a / lens_cache" >> "$ST"; cleanup; exit 5; }
PLAN="protocol/planA.json"
# ---------------------------------------------------------------- focused tests (development workloads and seeds)
# a testsC.json with all_pass false stays on disk and stops every resumed run (deliberate: a failed test needs a recorded decision)
if [ ! -f "$ROOT/C/testsC.json" ]; then
  step tests
  ( export SI123A_DEV=dev
    "$PY" -u testC123a.py "$DEVROOT" "$ROOT/C/testsC.json" >> "$ROOT/logsC/tests.log" 2>&1 )
fi
"$PY" - "$ROOT/C/testsC.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; cleanup; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); print('all_pass', t['all_pass']); sys.exit(0 if t['all_pass'] else 1)
EOF
# ---------------------------------------------------------------- primary probes
step probes
"$PY" -c "
import json
P = json.load(open('$PLAN'))
jobs = [(wl, v, k, P['spp'].get(wl[0], P['spp']['default'])) for wl, views in P['workloads'].items() for v in views for k in (0, 1)]
jobs.sort(key=lambda j: 0 if j[1] == 'VTLL' else 1)          # the long (full class-1 factorial) jobs first
for j in jobs:
    print(*j)
" | tr -d '\r' > "$ROOT/logsC/probe_jobs.txt"
[ -s "$ROOT/logsC/probe_jobs.txt" ] || { echo "STOP empty plan" >> "$ST"; cleanup; exit 7; }
run_probe() { "$PY" -u jobsC123a.py "$ROOT" probe $1 $2 $3 $4 > "$ROOT/logsC/prC_$1_$2_s$3.log" 2>&1 || echo "PROBE_FAILED $1 $2 $3 $(date +%T)" | tee -a "$ST" >> "$FAILS"; }
export -f run_probe; export PY ROOT ST FAILS
xargs -P "$NPAR" -L 1 bash -c 'run_probe "$@"' _ < "$ROOT/logsC/probe_jobs.txt"
if [ -s "$FAILS" ]; then echo "STOP probe failures ($(wc -l < "$FAILS"))" >> "$ST"; cleanup; exit 6; fi
# ---------------------------------------------------------------- non-negativity jobs (dielectric workloads)
step nonneg
"$PY" -c "
import json
P = json.load(open('$PLAN'))
for wl in P['workloads']:
    if wl[0] in 'SL':
        print(wl)
" | tr -d '\r' > "$ROOT/logsC/nonneg_jobs.txt"
run_nn() { "$PY" -u jobsC123a.py "$ROOT" nonneg $1 > "$ROOT/logsC/nn_$1.log" 2>&1 || echo "NONNEG_FAILED $1 $(date +%T)" | tee -a "$ST" >> "$FAILS"; }
export -f run_nn
xargs -P "$NPAR" -L 1 bash -c 'run_nn "$@"' _ < "$ROOT/logsC/nonneg_jobs.txt"
if [ -s "$FAILS" ]; then echo "STOP nonneg failures ($(wc -l < "$FAILS"))" >> "$ST"; cleanup; exit 9; fi
step analyze
"$PY" -u analyzeC123a.py "$ROOT" "$PLAN" > "$ROOT/logsC/analyze.log" 2>&1 || { echo "STOP analyze failed" >> "$ST"; cleanup; exit 8; }
echo "DONE $(date '+%F %T')" >> "$ST"
cleanup
