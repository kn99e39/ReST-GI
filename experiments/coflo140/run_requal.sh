#!/bin/bash
# WL140 requalification chain (protocol_requal.json, amendment 1) on LabServer69. One detached chain; status in
# requal2/run.status. The package under test is a snapshot of the development tree taken when the chain is launched
# (snap_requal, hashes in requal2/snapshot.sha256). Every step waits while a HOLD file exists (the other project on
# the card sets it). Two lanes: the three Phase D runs one after another (about 13 GB each), the two I5 runs beside
# them (about 5 GB).
set -uE
ROOT=$HOME/rest_coflo140
RQ=$ROOT/requal2
LOGS=$RQ/logs
ST=$RQ/run.status
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$LOGS"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
export PYTHONUTF8=1 PATH=$ROOT/bin:$PATH
SNAP=$ROOT/snap_requal
if [ ! -d "$SNAP" ]; then
  mkdir -p "$SNAP"
  cp -r "$ROOT/dev/coflo" "$ROOT/dev/tests" "$ROOT/dev/experiments" "$ROOT/dev/COMMIT" "$SNAP/"
  ln -s "$ROOT/repo/results" "$SNAP/results"
  ( cd "$SNAP" && find coflo tests experiments/coflo139 -type f -name "*.py" | sort | xargs sha256sum ) > "$RQ/snapshot.sha256"
fi
echo "SNAPSHOT $(sha256sum "$RQ/snapshot.sha256" | cut -c1-16)" >> "$ST"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 5; done ) >> "$RQ/gpu.log" 2>&1 &
MON=$!
echo "START $(date -Is)" >> "$ST"

gate() {
  while [ -f "$ROOT/HOLD" ]; do sleep 30; done
}

step() {    # step <name> <tree> <dev json or -> <script and args>
  local name=$1 tree=$2 dev=$3; shift 3
  [ -f "$LOGS/$name.ok" ] && return 0
  for attempt in 1 2 3; do
    gate
    echo "RUN $name attempt $attempt $(date +%T)" >> "$ST"
    if ( cd "$ROOT/$tree" && { [ "$dev" = - ] || export COFLO139_D_DEV=$dev; } && "$PY" -u -B "$@" > "$LOGS/$name.attempt$attempt.log" 2>&1 ); then
      echo "OK $name $(date +%T)" >> "$ST"; touch "$LOGS/$name.ok"; return 0
    fi
    echo "FAIL $name attempt $attempt $(date +%T)" >> "$ST"
    sleep 20
  done
  echo "STOPPED $name" >> "$ST"
  return 0
}

D=experiments/coflo139/phase_d.py
phase_d() {   # phase_d <run> <tree>
  local run=$1 tree=$2
  local out=results/coflo140/requal/$run/phase_d
  mkdir -p "$ROOT/repo/$out"
  [ -e "$ROOT/repo/$out/reference" ] || ln -s "$ROOT/repo/results/coflo139/phase_d/reference" "$ROOT/repo/$out/reference"
  local dev=$RQ/dev_$run.json
  echo "{\"out\": \"$out\"}" > "$dev"
  for g in coat_iid_1 coat_iid_0 coat_hard_1; do step "${run}_group_$g" "$tree" "$dev" $D group $g; done
  step "${run}_accounting" "$tree" "$dev" $D accounting
  for s in diffuse_to_glossy glossy_to_diffuse glossy_to_glossy transmission_to_diffuse near_mirror_to_glossy surface_medium_surface; do
    step "${run}_sequence_$s" "$tree" "$dev" $D sequence $s
  done
  step "${run}_dielectric" "$tree" "$dev" $D dielectric
  for g in near sss area; do step "${run}_group_$g" "$tree" "$dev" $D group $g; done
  step "${run}_score" "$tree" "$dev" experiments/coflo139/phase_d_score.py
  echo "RUN_DONE $run $(date +%T)" >> "$ST"
}

i5() {        # i5 <run> <tree>
  local run=$1 tree=$2 R=experiments/coflo139/requalify_i5.py
  [ -d "$ROOT/repo/results/coflo140/requal/$run/i5" ] && return 0
  ls "$LOGS/${run}_i5_"*.ok > /dev/null 2>&1 || rm -rf "$ROOT/repo/results/coflo139/i5_requalify"
  for w in S128 L132; do
    step "${run}_i5_${w}_maps" "$tree" - $R $w maps
    step "${run}_i5_${w}_readout" "$tree" - $R $w readout
  done
  step "${run}_i5_compare" "$tree" - $R compare
  mkdir -p "$ROOT/repo/results/coflo140/requal/$run"
  mv "$ROOT/repo/results/coflo139/i5_requalify" "$ROOT/repo/results/coflo140/requal/$run/i5"
  echo "I5_DONE $run $(date +%T)" >> "$ST"
}

step new_unittest snap_requal - -W ignore -m unittest tests.test_coflo_surfaces tests.test_coflo_mesh_carrier tests.test_coflo_layout \
  tests.test_coflo_optical_room tests.test_coflo_transport_b1 tests.test_coflo_transport_b2 tests.test_coflo_transport_b2c \
  tests.test_coflo_transport_b2e tests.test_coflo_scene_state tests.test_coflo_materials_b2d
[ -f "$LOGS/new_unittest.ok" ] || { echo "ABORT unit tests of the new package fail $(date +%T)" >> "$ST"; kill $MON 2>/dev/null; exit 1; }
( i5 new snap_requal; i5 base base; echo "LANE_DONE i5 $(date +%T)" >> "$ST" ) &
LANE=$!
phase_d base base
phase_d new snap_requal
phase_d base2 base
while kill -0 $LANE 2>/dev/null; do sleep 20; done
kill $MON 2>/dev/null || true
echo "DONE $(date -Is)" >> "$ST"
