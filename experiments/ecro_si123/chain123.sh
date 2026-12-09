#!/bin/bash
# WL123 Stage A primary chain (one detached chain on the local RTX 5080, Git Bash): code / protocol hash check, focused tests, incident
# tables, factorial probe passes (NPAR concurrent processes: the probe walks are host-bound), analysis. Resumable: every job skips
# finished outputs. Usage: chain123.sh <run root> [NPAR]
set -E -o pipefail
ROOT=${1:?run root}; NPAR=${2:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PY=${PY:-/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe}
export PYTHONUTF8=1 D01_LOOP_RECORD=0
unset SI123_DEV
mkdir -p "$ROOT/A" "$ROOT/logs"
mkdir "$ROOT/chain.lockdir" 2>/dev/null || { echo "chain already running (remove $ROOT/chain.lockdir if stale)"; exit 1; }
ST="$ROOT/chain.status"
cleanup() { rmdir "$ROOT/chain.lockdir" 2>/dev/null; }
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"; cleanup' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; cleanup; exit 2' INT TERM HUP
echo "START $(date '+%F %T') NPAR=$NPAR pid $$" >> "$ST"
"$PY" -u make_protocol123.py check > "$ROOT/protocol_check.log" 2>&1 || { echo "HASH_MISMATCH" >> "$ST"; cleanup; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
[ -d "$ROOT/wl119a" ] || { echo "STOP no wl119a configurations in $ROOT" >> "$ST"; cleanup; exit 5; }
if [ ! -f "$ROOT/A/tests.json" ]; then step tests; "$PY" -u test123.py "$ROOT" > "$ROOT/logs/tests.log" 2>&1; fi
"$PY" - "$ROOT/A/tests.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; cleanup; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); ok = all(v['pass'] for v in t.values()); print('all_ok', ok); sys.exit(0 if ok else 1)
EOF
PLAN="protocol/plan123.json"          # relative to $HERE (cwd): Windows Python does not resolve /c/... paths inside -c code
# Windows Python prints CRLF: strip CR from everything the chain reads back (amendment 2)
mapfile -t WLS < <("$PY" -c "import json; print('\n'.join(json.load(open('$PLAN'))['workloads']))" | tr -d '\r')
NDIR=$("$PY" -c "import json; print(json.load(open('$PLAN'))['ndir'])" | tr -d '\r')
[ "${#WLS[@]}" -gt 0 ] && [ -n "$NDIR" ] || { echo "STOP empty plan" >> "$ST"; cleanup; exit 7; }
step gtab
for wl in "${WLS[@]}"; do for r in 0 1; do
  "$PY" -u jobs123.py "$ROOT" gtab "$wl" "$r" "$NDIR" >> "$ROOT/logs/gtab.log" 2>&1 || { echo "STOP gtab failed $wl $r" >> "$ST"; cleanup; exit 8; }
done; done
step probes
"$PY" -c "
import json
P = json.load(open('$PLAN'))
for wl, views in P['workloads'].items():
    for v in views:
        for k in (0, 1):
            print(wl, v, k, P['spp'].get(wl[0], P['spp']['default']))
" | tr -d '\r' > "$ROOT/logs/probe_jobs.txt"
run_probe() { "$PY" -u jobs123.py "$ROOT" probe $1 $2 $3 $4 > "$ROOT/logs/pr_$1_$2_s$3.log" 2>&1 || echo "PROBE_FAILED $1 $2 $3 $(date +%T)" >> "$ST"; }
export -f run_probe; export PY ROOT ST
xargs -P "$NPAR" -L 1 bash -c 'run_probe "$@"' _ < "$ROOT/logs/probe_jobs.txt"
if grep -q PROBE_FAILED "$ST"; then echo "STOP probe failures" >> "$ST"; cleanup; exit 6; fi
step analyze; "$PY" -u analyze123.py "$ROOT" "$PLAN" > "$ROOT/logs/analyze.log" 2>&1
echo "DONE $(date '+%F %T')" >> "$ST"
cleanup
