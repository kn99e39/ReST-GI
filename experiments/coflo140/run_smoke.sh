#!/bin/bash
# WL140 development smoke on LabServer69 (no confirmatory result): runs every new code path once at small scale from
# the development tree. Waits only for the HOLD file; a failed step is recorded and the chain goes on.
set -uE
ROOT=$HOME/rest_coflo140
SM=$ROOT/smoke
DEV=$ROOT/dev
LOGS=$SM/logs
ST=$SM/run.status
OUT=$ROOT/repo/results/coflo140/dev
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$LOGS" "$OUT"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
export PYTHONUTF8=1 PATH=$ROOT/bin:$PATH
echo "START $(date -Is)" >> "$ST"
step() {
  local name=$1; shift
  [ -f "$LOGS/$name.ok" ] && return 0
  while [ -f "$ROOT/HOLD" ]; do sleep 20; done
  echo "RUN $name $(date +%T)" >> "$ST"
  local t0=$SECONDS
  if ( cd "$DEV" && "$PY" -u -B "$@" > "$LOGS/$name.log" 2>&1 ); then
    echo "OK $name $((SECONDS - t0))s" >> "$ST"; touch "$LOGS/$name.ok"
  else
    echo "FAIL $name $((SECONDS - t0))s" >> "$ST"
  fi
  return 0
}
E=experiments/coflo140
step unittest -m unittest tests.test_coflo_layout tests.test_coflo_mesh_carrier tests.test_coflo_surfaces
step room_probe $E/state_probe.py devroom --out "$OUT/devroom"
step room_reference $E/reference.py devroom --depth 6 --spp 64 --out "$OUT/devroom"
step room_state0 $E/scene_run.py state $E/dev_room.json --half 0
step room_state1 $E/scene_run.py state $E/dev_room.json --half 1
step room_score $E/scene_run.py score $E/dev_room.json
step room_train $E/scene_train.py $E/dev_room.json --probe 16
RC="--resolution 64 --launches 2 --packets 1048576 --spp 4 --seed 1391000 --budget-gb 11 --out $OUT/retention_smoke"
step ret_readout $E/retention.py --fixture coat:test83_iid_1_L2 --mode readout --reps B-F2,B-L --depth 3 $RC
step ret_composed $E/retention.py --fixture coat:test83_iid_1_L2 --mode composed --reps B-L --depth 3 $RC
step ret_area $E/retention.py --fixture area:baseline --mode readout --reps E-F2,E-L --depth 4 $RC
step lr3_layout $E/state_probe.py lr3 --layout-only --out "$OUT/lr3"
step bmw27_layout $E/state_probe.py bmw27 --layout-only --out "$OUT/bmw27"
step lr3_reference $E/reference.py lr3 --depth 6 --spp 4 --out "$OUT/lr3"
step lr3_state0 $E/scene_run.py state $E/dev_lr3.json --half 0
echo "DONE $(date -Is)" >> "$ST"
