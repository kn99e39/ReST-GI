#!/bin/bash
# WL140 requalification, amendment 2 (protocol_requal.json): the `new` run repeated as `new2` on the final package,
# the snapshot the target-scene chains run on (snap_lr3), judged against the base and base2 runs of requal2.
#   run_requal_final.sh [<command to run afterwards under the same hold> ...]
# One detached chain, status requal3/run.status. It reserves the whole device when it is launched (gpu_slots, the
# reservation the target-scene chains respect) and keeps it to its end, so nothing of the batch runs beside it:
#   wait for the retention summary -> unit tests of the package -> Phase D steps and score, I5 beside them ->
#   comparisons (CPU) -> the command given as arguments (a development chain, told of the hold by OWN_SLOT)
set -uE
ROOT=$HOME/rest_coflo140
RQ=$ROOT/requal3
LOGS=$RQ/logs
ST=$RQ/run.status
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
TREE=snap_lr3
RUN=new2
RES=$ROOT/repo/results/coflo140/requal
mkdir -p "$LOGS" "$ROOT/gpu_slots"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
export PYTHONUTF8=1 PATH=$ROOT/bin:$PATH
OWN=$ROOT/gpu_slots/requal3.exclusive.$$
until ( flock 9
        for f in "$ROOT/gpu_slots"/*; do
          [ -f "$f" ] || continue
          kill -0 "${f##*.}" 2>/dev/null || { rm -f "$f"; continue; }
          exit 1
        done
        echo 24000 > "$OWN"
      ) 9> "$ROOT/gpu_slots.lock"; do sleep 30; done
echo "QUEUED $(date -Is) device held; package $TREE $(sha256sum "$ROOT/scene_lr3/snapshot.sha256" | cut -c1-16)" >> "$ST"
while [ ! -f "$ROOT/repo/results/coflo140/retention/summary.json" ]; do sleep 60; done
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 5; done ) >> "$RQ/gpu.log" 2>&1 &
MON=$!
echo "START $(date -Is)" >> "$ST"

step() {    # step <name> <dev json or -> <script and args>
  local name=$1 dev=$2; shift 2
  [ -f "$LOGS/$name.ok" ] && return 0
  for attempt in 1 2 3; do
    while [ -f "$ROOT/HOLD" ]; do sleep 30; done
    echo "RUN $name attempt $attempt $(date +%T)" >> "$ST"
    if ( cd "$ROOT/$TREE" && { [ "$dev" = - ] || export COFLO139_D_DEV=$dev; } && "$PY" -u -B "$@" > "$LOGS/$name.attempt$attempt.log" 2>&1 ); then
      echo "OK $name $(date +%T)" >> "$ST"; touch "$LOGS/$name.ok"; return 0
    fi
    echo "FAIL $name attempt $attempt $(date +%T)" >> "$ST"
    sleep 20
  done
  echo "STOPPED $name" >> "$ST"
  return 0
}

D=experiments/coflo139/phase_d.py
phase_d() {
  local out=results/coflo140/requal/$RUN/phase_d
  mkdir -p "$ROOT/repo/$out"
  [ -e "$ROOT/repo/$out/reference" ] || ln -s "$ROOT/repo/results/coflo139/phase_d/reference" "$ROOT/repo/$out/reference"
  local dev=$RQ/dev_$RUN.json
  echo "{\"out\": \"$out\"}" > "$dev"
  for g in coat_iid_1 coat_iid_0 coat_hard_1; do step "${RUN}_group_$g" "$dev" $D group $g; done
  step "${RUN}_accounting" "$dev" $D accounting
  for s in diffuse_to_glossy glossy_to_diffuse glossy_to_glossy transmission_to_diffuse near_mirror_to_glossy surface_medium_surface; do
    step "${RUN}_sequence_$s" "$dev" $D sequence $s
  done
  step "${RUN}_dielectric" "$dev" $D dielectric
  for g in near sss area; do step "${RUN}_group_$g" "$dev" $D group $g; done
  step "${RUN}_score" "$dev" experiments/coflo139/phase_d_score.py
  echo "RUN_DONE $RUN $(date +%T)" >> "$ST"
}

i5() {
  local R=experiments/coflo139/requalify_i5.py
  [ -d "$RES/$RUN/i5" ] && return 0
  ls "$LOGS/${RUN}_i5_"*.ok > /dev/null 2>&1 || rm -rf "$ROOT/repo/results/coflo139/i5_requalify"
  for w in S128 L132; do
    step "${RUN}_i5_${w}_maps" - $R $w maps
    step "${RUN}_i5_${w}_readout" - $R $w readout
  done
  step "${RUN}_i5_compare" - $R compare
  mkdir -p "$RES/$RUN"
  mv "$ROOT/repo/results/coflo139/i5_requalify" "$RES/$RUN/i5"
  echo "I5_DONE $RUN $(date +%T)" >> "$ST"
}

step ${RUN}_unittest - -W ignore -m unittest tests.test_coflo_surfaces tests.test_coflo_mesh_carrier tests.test_coflo_layout \
  tests.test_coflo_optical_room tests.test_coflo_transport_b1 tests.test_coflo_transport_b2 tests.test_coflo_transport_b2c \
  tests.test_coflo_transport_b2e tests.test_coflo_scene_state tests.test_coflo_materials_b2d
if [ -f "$LOGS/${RUN}_unittest.ok" ]; then
  ( i5; echo "LANE_DONE i5 $(date +%T)" >> "$ST" ) &
  LANE=$!
  phase_d
  while kill -0 $LANE 2>/dev/null; do sleep 20; done
  FROZEN=$ROOT/repo/results/coflo139/phase_d/scores.json
  "$PY" -B "$RQ/requal_compare.py" "$RES" "$FROZEN" "$RES/compare.json" new > "$LOGS/compare_new.log" 2>&1 || echo "FAIL compare new" >> "$ST"
  "$PY" -B "$RQ/requal_compare.py" "$RES" "$FROZEN" "$RES/compare_$RUN.json" "$RUN" > "$LOGS/compare_$RUN.log" 2>&1 || echo "FAIL compare $RUN" >> "$ST"
  echo "COMPARED $(date +%T)" >> "$ST"
else
  echo "ABORT unit tests of the final package fail $(date +%T)" >> "$ST"
fi
kill $MON 2>/dev/null || true
if [ $# -gt 0 ]; then
  echo "AFTER $* $(date +%T)" >> "$ST"
  OWN_SLOT=$OWN "$@" || echo "AFTER_FAILED $(date +%T)" >> "$ST"
fi
rm -f "$OWN"
echo "DONE $(date -Is)" >> "$ST"
