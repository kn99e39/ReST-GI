#!/bin/bash
# WL139 Stage 2 Phase C training chain (protocol_phase_c.json). Steps run sequentially on the local RTX 5080 (two
# concurrent generator cases exceed 16 GB and slow both). Each step is rerun up to three times on failure (a generator
# resumes from its last checkpoint); a fourth failure is recorded and the chain continues. Every step skips work whose
# output exists, so a relaunch resumes the chain.
# Status: <out>/run.status, logs: <out>/logs/.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
PY=./external/8dna26/.venv-cu128/Scripts/python.exe
OUT=results/coflo139/phase_c
mkdir -p "$OUT/logs"
STATUS="$OUT/run.status"
echo "START $(date -Is) $(git rev-parse HEAD)" >> "$STATUS"

step() {
  local name=$1; shift
  for attempt in 1 2 3 4; do
    echo "RUN $name attempt $attempt $(date -Is)" >> "$STATUS"
    if "$PY" -u -B experiments/coflo139/phase_c.py "$@" > "$OUT/logs/$name.attempt$attempt.log" 2>&1; then
      echo "OK $name $(date -Is)" >> "$STATUS"
      return 0
    fi
    echo "FAIL $name attempt $attempt $(date -Is)" >> "$STATUS"
  done
  echo "STOPPED $name" >> "$STATUS"
}

step compilers compilers
step medium medium
for c in near sss area; do step "operators_$c" operators "$c"; done
for c in near area sss; do step "generator_$c" generator "$c"; done
echo "DONE $(date -Is)" >> "$STATUS"
