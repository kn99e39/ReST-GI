#!/bin/bash
# WL121 primary chain (one detached chain on LabServer69): code / protocol hash check, contract tests, G_fit, held-out and fixture
# object jobs, costs, analysis, figures. Resumable: every job skips finished outputs. Usage: chain121.sh <run root> [SCALE]
set -E -o pipefail
ROOT=${1:?run root}; SCALE=${2:-1}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO/experiments/ecro_rc121"
source ~/NeuralShaderDemo/external/8dna26/.venv/bin/activate
mkdir -p "$ROOT"
exec 9>"$ROOT/chain.lock"; flock -n 9 || { echo "chain already running"; exit 1; }
ST="$ROOT/chain.status"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
trap 'echo "SIGNAL $(date +%T)" >> "$ST"; exit 2' INT TERM HUP
echo "START $(date '+%F %T') SCALE=$SCALE" >> "$ST"
python -u make_protocol121.py check || { echo "HASH_MISMATCH" >> "$ST"; exit 3; }
step() { echo "STEP $1 $(date +%T)" >> "$ST"; }
step tests;   python -u test121.py out="$ROOT/tests" > "$ROOT/tests.log" 2>&1
python - "$ROOT/tests/tests.json" <<'EOF' || { echo "STOP tests failed" >> "$ST"; exit 4; }
import json, sys
t = json.load(open(sys.argv[1])); bad = [k for k, v in t.items() if not v.get('ok', True)]
print('failed tests:', bad); sys.exit(1 if bad else 0)
EOF
for o in S LZ O; do step "fit $o"; python -u jobs121.py fitjob $o out="$ROOT/fit" scale=$SCALE > "$ROOT/fit_$o.log" 2>&1; done
for o in S LZ O; do step "heldout $o"; python -u jobs121.py objectjob $o heldout out="$ROOT/obj" scale=$SCALE > "$ROOT/obj_heldout_$o.log" 2>&1; done
for o in S LZ O; do step "fixture $o"; python -u jobs121.py objectjob $o fixture out="$ROOT/obj" scale=$SCALE > "$ROOT/obj_fixture_$o.log" 2>&1; done
step bench;   python -u bench121.py out="$ROOT/bench" scale=$SCALE > "$ROOT/bench.log" 2>&1
step analyze; python -u analyze121.py run="$ROOT" > "$ROOT/analyze.log" 2>&1
step figs;    python -u fig121.py run="$ROOT" > "$ROOT/fig.log" 2>&1
echo "DONE $(date '+%F %T')" >> "$ST"
