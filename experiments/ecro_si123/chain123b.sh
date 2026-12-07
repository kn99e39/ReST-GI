#!/bin/bash
# WL123 Stage B primary chain (one detached chain on the local RTX 5080, Git Bash): code / protocol hash check, focused tests on the
# development workloads (DEVROOT, development seeds), practical source tables, EXC chain realisations + first-object tables, cost
# measurement, factorial probe passes (NPAR concurrent processes), analysis. Resumable: every job skips finished outputs.
# Usage: chain123b.sh <run root (the Stage A root)> <development root> [NPAR]
set -E -o pipefail
ROOT=${1:?run root}; DEVROOT=${2:?development root}; NPAR=${3:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PY=${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}
export PYTHONUTF8=1 D01_LOOP_RECORD=0
unset SI123_DEV
mkdir -p "$ROOT/B" "$ROOT/logsB"
mkdir "$ROOT/chainB.lockdir" 2>/dev/null || { echo "chain already running (remove $ROOT/chainB.lockdir if stale)"; exit 1; }
ST="$ROOT/chainB.status"
FAILS="$ROOT/logsB/probe_failures.$$"            # this run's probe failures only (the Stage A chain grepped its whole status file)
: > "$FAILS"
cleanup() { rmdir "$ROOT/chainB.lockdir" 2>/dev/null; }
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"; cleanup' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; cleanup; exit 2' INT TERM HUP
echo "START $(date '+%F %T') NPAR=$NPAR pid $$" >> "$ST"
"$PY" -u make_protocol123b.py check > "$ROOT/logsB/protocol_check.log" 2>&1 || { echo "HASH_MISMATCH" >> "$ST"; cleanup; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
[ -d "$ROOT/wl119a" ] && [ -d "$DEVROOT/wl119a" ] || { echo "STOP no wl119a configurations" >> "$ST"; cleanup; exit 5; }
PLAN="protocol/plan123.json"; DPLAN="protocol/planB_dev.json"
# ---------------------------------------------------------------- focused tests (development workloads and seeds)
if [ ! -f "$ROOT/B/testsB.json" ]; then
  step tests
  ( export SI123_DEV=dev
    mapfile -t DW < <("$PY" -c "import json; print('\n'.join(json.load(open('$DPLAN'))['workloads']))" | tr -d '\r')
    for wl in "${DW[@]}"; do "$PY" -u jobs123b.py "$DEVROOT" src "$wl" >> "$ROOT/logsB/tests.log" 2>&1; done
    for f in S L; do "$PY" -u jobs123b.py "$DEVROOT" exc "$f" "$DPLAN" >> "$ROOT/logsB/tests.log" 2>&1; done
    "$PY" -u test123b.py "$DEVROOT" "$DPLAN" "$ROOT/B/testsB.json" >> "$ROOT/logsB/tests.log" 2>&1 )
fi
"$PY" - "$ROOT/B/testsB.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; cleanup; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); print('all_pass', t['all_pass']); sys.exit(0 if t['all_pass'] else 1)
EOF
# ---------------------------------------------------------------- primary
mapfile -t WLS < <("$PY" -c "import json; print('\n'.join(json.load(open('$PLAN'))['workloads']))" | tr -d '\r')
[ "${#WLS[@]}" -gt 0 ] || { echo "STOP empty plan" >> "$ST"; cleanup; exit 7; }
step src
for wl in "${WLS[@]}"; do
  "$PY" -u jobs123b.py "$ROOT" src "$wl" >> "$ROOT/logsB/src.log" 2>&1 || { echo "STOP src failed $wl" >> "$ST"; cleanup; exit 8; }
done
step exc
for f in S L; do
  "$PY" -u jobs123b.py "$ROOT" exc "$f" "$PLAN" >> "$ROOT/logsB/exc.log" 2>&1 || { echo "STOP exc failed $f" >> "$ST"; cleanup; exit 9; }
done
step cost
for f in S L; do
  "$PY" -u jobs123b.py "$ROOT" cost "$f" "$PLAN" >> "$ROOT/logsB/cost.log" 2>&1 || { echo "STOP cost failed $f" >> "$ST"; cleanup; exit 10; }
done
step probes
"$PY" -c "
import json
P = json.load(open('$PLAN'))
for wl, views in P['workloads'].items():
    for v in views:
        for k in (0, 1):
            print(wl, v, k, P['spp'].get(wl[0], P['spp']['default']))
" | tr -d '\r' > "$ROOT/logsB/probe_jobs.txt"
run_probe() { "$PY" -u jobs123b.py "$ROOT" probe $1 $2 $3 $4 > "$ROOT/logsB/prB_$1_$2_s$3.log" 2>&1 || echo "PROBE_FAILED $1 $2 $3 $(date +%T)" | tee -a "$ST" >> "$FAILS"; }
export -f run_probe; export PY ROOT ST FAILS
xargs -P "$NPAR" -L 1 bash -c 'run_probe "$@"' _ < "$ROOT/logsB/probe_jobs.txt"
if [ -s "$FAILS" ]; then echo "STOP probe failures ($(wc -l < "$FAILS"))" >> "$ST"; cleanup; exit 6; fi
step analyze; "$PY" -u analyze123b.py "$ROOT" "$PLAN" > "$ROOT/logsB/analyze.log" 2>&1
echo "DONE $(date '+%F %T')" >> "$ST"
cleanup
