#!/bin/bash
# WL139 Stage 2 Phase A confirmatory chain (protocol_phase_a.json). Each step is rerun once on failure; a second
# failure is recorded and the chain continues with the next step. Status: <out>/run.status, logs: <out>/logs/.
set -u
cd "$(dirname "$0")/../.."
PY=./external/8dna26/.venv-cu128/Scripts/python.exe
OUT=${1:-results/coflo139/phase_a}
mkdir -p "$OUT/logs"
STATUS="$OUT/run.status"
echo "START $(date -Is)" > "$STATUS"
COMMON="--resolution 256 --launches 32 --packets 4194304 --spp 64 --seed 1391000 --out $OUT"

step() {
  local name=$1; shift
  for attempt in 1 2; do
    echo "RUN $name attempt $attempt $(date -Is)" >> "$STATUS"
    if "$PY" -u -B "$@" > "$OUT/logs/$name.attempt$attempt.log" 2>&1; then
      echo "OK $name $(date -Is)" >> "$STATUS"
      return 0
    fi
    echo "FAIL $name attempt $attempt $(date -Is)" >> "$STATUS"
  done
  echo "STOPPED $name" >> "$STATUS"
}

for fd in area:baseline:16 coat:test83_iid_1_L2:3 coat:test83_iid_0_L2:3 coat:test83_hard_1_L1:3 near:0:6 sss:0:6; do
  f=${fd%:*}; d=${fd##*:}; tag=${f//:/_}
  step "${tag}_R0" experiments/coflo139/phase_a_reference.py --fixture "$f" --resolution 256 --spp 1024 --depth "$d" --seed 1395000 --out "$OUT"
  step "${tag}_readout_E" experiments/coflo139/phase_a.py --fixture "$f" --mode readout --reps E-A,E-F1,E-F2 --depth "$d" $COMMON
  step "${tag}_readout_B" experiments/coflo139/phase_a.py --fixture "$f" --mode readout --reps B-A,B-F1,B-F2 --depth "$d" $COMMON
  for r in E-A E-F1 E-F2 B-A B-F1 B-F2; do
    step "${tag}_composed_$r" experiments/coflo139/phase_a.py --fixture "$f" --mode composed --reps "$r" --depth "$d" $COMMON
  done
done
echo "DONE $(date -Is)" >> "$STATUS"
