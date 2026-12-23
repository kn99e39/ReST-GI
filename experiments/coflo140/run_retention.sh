#!/bin/bash
# WL140 retention chain (protocol_retention.json) on LabServer69. Starts after the requalification chain has ended;
# every step waits for the GPU to be free of other work and for no HOLD file. Status: retention/run.status.
set -uE
ROOT=$HOME/rest_coflo140
RT=$ROOT/retention
OUT=$ROOT/repo/results/coflo140/retention
LOGS=$RT/logs
ST=$RT/run.status
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$LOGS" "$OUT"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
export PYTHONUTF8=1 PATH=$ROOT/bin:$PATH
# The code under test is a snapshot of the development tree taken when this chain is launched.
SNAP=$ROOT/snap_retention
if [ ! -d "$SNAP" ]; then
  mkdir -p "$SNAP"
  cp -r "$ROOT/dev/coflo" "$ROOT/dev/tests" "$ROOT/dev/experiments" "$ROOT/dev/COMMIT" "$SNAP/"
  ln -s "$ROOT/repo/results" "$SNAP/results"
  ( cd "$SNAP" && find coflo tests experiments/coflo139 experiments/coflo140 -type f \( -name "*.py" -o -name "*.json" -o -name "*.sh" \) | sort | xargs sha256sum ) > "$RT/snapshot.sha256"
fi
echo "QUEUED $(date -Is) snapshot $(sha256sum "$RT/snapshot.sha256" | cut -c1-16)" >> "$ST"
while ! grep -q "^COMPLETE\|^ABORT" "$ROOT/requal2/run.status" 2>/dev/null; do sleep 60; done
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 5; done ) >> "$RT/gpu.log" 2>&1 &
MON=$!
echo "START $(date -Is)" >> "$ST"

gate() {
  while [ -f "$ROOT/HOLD" ]; do sleep 30; done
}

step() {
  local name=$1; shift
  [ -f "$LOGS/$name.ok" ] && return 0
  for attempt in 1 2 3; do
    gate
    echo "RUN $name attempt $attempt $(date +%T)" >> "$ST"
    if ( cd "$SNAP" && "$PY" -u -B "$@" > "$LOGS/$name.attempt$attempt.log" 2>&1 ); then
      echo "OK $name $(date +%T)" >> "$ST"; touch "$LOGS/$name.ok"; return 0
    fi
    echo "FAIL $name attempt $attempt $(date +%T)" >> "$ST"
    sleep 20
  done
  echo "STOPPED $name" >> "$ST"
  return 0
}

step unittest -W ignore -m unittest tests.test_coflo_layout tests.test_coflo_surfaces tests.test_coflo_mesh_carrier \
  tests.test_coflo_transport_b1 tests.test_coflo_transport_b2 tests.test_coflo_scene_state
[ -f "$LOGS/unittest.ok" ] || { echo "ABORT unit tests of the snapshot fail $(date +%T)" >> "$ST"; kill $MON 2>/dev/null; exit 1; }
R=experiments/coflo140/retention.py
COMMON="--resolution 256 --launches 32 --packets 4194304 --spp 64 --seed 1391000 --budget-gb 11 --out $OUT"
for fd in coat:test83_iid_1_L2:3 coat:test83_iid_0_L2:3 coat:test83_hard_1_L1:3 near:0:6 sss:0:6 area:baseline:16; do
  f=${fd%:*}; d=${fd##*:}; tag=${f//:/_}
  step "${tag}_readout_E" $R --fixture "$f" --mode readout --reps E-F2,E-L --depth "$d" $COMMON
  step "${tag}_readout_B" $R --fixture "$f" --mode readout --reps B-F2,B-L --depth "$d" $COMMON
  for r in E-L B-L E-F2 B-F2; do
    step "${tag}_composed_$r" $R --fixture "$f" --mode composed --reps "$r" --depth "$d" $COMMON
  done
  step "${tag}_score" experiments/coflo139/phase_a_score.py "$OUT/${tag}_readout_B-F2_B-L.npz" "$OUT/${tag}_composed_E-L.npz" \
    "$OUT/${tag}_composed_B-L.npz" "$OUT/${tag}_composed_E-F2.npz" "$OUT/${tag}_composed_B-F2.npz" \
    --control "$OUT/${tag}_readout_E-F2_E-L.npz" --reference "$ROOT/repo/results/coflo139/phase_a/${tag}_R0.npz" --out "$OUT/${tag}_rows.json"
done
step summary experiments/coflo140/retention_summary.py "$OUT" "$OUT/summary.json"
kill $MON 2>/dev/null || true
echo "DONE $(date -Is)" >> "$ST"
