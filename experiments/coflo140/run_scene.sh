#!/bin/bash
# WL140 target-scene chain on LabServer69:
#   run_scene.sh <run name> <protocol json, relative to the tree> [<start gate>] [<training gate>]
# A gate is "<status file>" (waits for a line DONE or ABORT) or "<status file>::<grep pattern>".
#
# One detached chain per scene. It snapshots the development tree when it is launched, waits for the retention rows
# (brief: before any target-scene result) and for the start gate, then runs, each step up to three attempts (the
# training gate is waited for before the training probe: it keeps the training of this scene and the last steps of
# the scene before it from holding the GPU together):
#   unit tests of the snapshot -> reference R0 -> oracle arm (two halves, score) -> discarded training probe ->
#   Global-generator training (family arm, resumable) -> family arm with the selected generator (two halves, score)
# A protocol with "carrier_check": true gets the carrier check of its (budgeted) carrier after the unit tests.
# A protocol with "reference_split" gets, after R0, the path-traced reference split by whether a path scatters on a
# shape outside the carrier (reference_split.py) and, after the score of each arm, the diagnostic rows against the
# part the carrier can hold (score_split.py).
# Status: scene_<name>/run.status (DONE at the end; STOPPED <step> for a step that failed three times).
# Environment: NEED_MIB / CAP_MIB (device memory reservation, below); EXCLUSIVE=1 holds the whole device from the
# launch to the end, so the chains of the batch wait (development checks: never beside a confirmatory step);
# STEP_TIMEOUT=<seconds> ends a step that runs longer (a development chain must not hold the device for ever);
# OWN_SLOT=<slot file> names such a hold taken by the chain that runs this one (run_requal_final.sh).
set -uE
NAME=$1
PROTO=$2
AFTER=${3:-}
AFTER_TRAIN=${4:-}
gate() {        # gate "<file>[::<pattern>]"
  [ -z "$1" ] && return 0
  local file=${1%%::*} pattern='^DONE\|^ABORT'
  [ "$file" != "$1" ] && pattern=${1#*::}
  while ! grep -q "$pattern" "$file" 2>/dev/null; do sleep 60; done
  return 0
}
ROOT=$HOME/rest_coflo140
RUN=$ROOT/scene_$NAME
LOGS=$RUN/logs
ST=$RUN/run.status
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$LOGS"
trap 'echo "FAILED line $LINENO $(date +%T)" >> "$ST"' ERR
export PYTHONUTF8=1 PATH=$ROOT/bin:$PATH
SNAP=$ROOT/snap_$NAME
if [ ! -d "$SNAP" ]; then
  mkdir -p "$SNAP"
  cp -r "$ROOT/dev/coflo" "$ROOT/dev/tests" "$ROOT/dev/experiments" "$ROOT/dev/COMMIT" "$SNAP/"
  ln -s "$ROOT/repo/datasets" "$SNAP/datasets"
  ln -s "$ROOT/repo/results" "$SNAP/results"
  ( cd "$SNAP" && find coflo tests experiments/coflo139 experiments/coflo140 -type f \( -name "*.py" -o -name "*.json" -o -name "*.sh" \) | sort | xargs sha256sum ) > "$RUN/snapshot.sha256"
fi
echo "QUEUED $(date -Is) snapshot $(sha256sum "$RUN/snapshot.sha256" | cut -c1-16) protocol $(sha256sum "$SNAP/$PROTO" | cut -c1-16)" >> "$ST"
field() { "$PY" -c "import functools,json,sys; print(functools.reduce(lambda d, k: d[k], sys.argv[2].split('.'), json.load(open(sys.argv[1]))))" "$SNAP/$PROTO" "$1"; }
SCENE=$(field scene); DEPTH=$(field depth); SPP=$(field reference.spp_per_half); RSEED=$(field reference.seed)
PSIZE=$(field patch_size); OUTREL=$(field out); PROBE=$(field training.probe_steps); PAR=$(field parallel_halves)
GATE=$(field wait_for_retention)
option() { "$PY" -c "import json,sys; v = json.load(open(sys.argv[1])).get(sys.argv[2]); print('' if v is None else v)" "$SNAP/$PROTO" "$1"; }
BUDGET=$(option surface_budget); CARRIER=$(option carrier_check)
suboption() { "$PY" -c "import json,sys; v = (json.load(open(sys.argv[1])).get(sys.argv[2]) or {}).get(sys.argv[3]); print('' if v is None else v)" "$SNAP/$PROTO" "$1" "$2"; }
SPLIT_SPP=$(suboption reference_split spp_per_half); SPLIT_SEED=$(suboption reference_split seed)
OUT=$SNAP/$OUTREL

# Device memory is shared between the chains of this batch by reservation: a step starts when the declared needs
# (NEED_MIB of each running step, one file per step in gpu_slots/) leave room for its own below CAP_MIB.
SLOTS=$ROOT/gpu_slots
NEED_MIB=${NEED_MIB:-11000}
CAP_MIB=${CAP_MIB:-23000}
OWN=${OWN_SLOT:-}
MINE=
mkdir -p "$SLOTS"
if [ -n "${EXCLUSIVE:-}" ]; then      # taken when no step of another chain holds a slot, kept to the end
  OWN=$SLOTS/$NAME.exclusive.$$
  until ( flock 9
          for f in "$SLOTS"/*; do
            [ -f "$f" ] || continue
            kill -0 "${f##*.}" 2>/dev/null || { rm -f "$f"; continue; }
            exit 1
          done
          echo "$CAP_MIB" > "$OWN"
        ) 9> "$ROOT/gpu_slots.lock"; do sleep 30; done
  MINE=$OWN
  echo "EXCLUSIVE $(date -Is)" >> "$ST"
fi
if [ "$GATE" = "True" ]; then
  while [ ! -f "$ROOT/repo/results/coflo140/retention/summary.json" ]; do sleep 60; done
fi
gate "$AFTER"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) $(free -g | awk 'NR==2{print $3 " GiB host"}')"; sleep 10; done ) >> "$RUN/gpu.log" 2>&1 &
MON=$!
echo "START $(date -Is)" >> "$ST"

reserve() {     # reserve <step name>: blocks; sets SLOT
  SLOT=$SLOTS/$NAME.$1.$$
  while true; do
    if ( flock 9
         used=0
         for f in "$SLOTS"/*; do
           [ -f "$f" ] || continue
           [ "$f" = "$OWN" ] && continue                                    # the device is this chain's already
           kill -0 "${f##*.}" 2>/dev/null || { rm -f "$f"; continue; }      # a chain that is gone holds nothing
           used=$((used + $(cat "$f")))
         done
         [ $((used + NEED_MIB)) -le "$CAP_MIB" ] && echo "$NEED_MIB" > "$SLOT"
       ) 9> "$ROOT/gpu_slots.lock"; then
      return 0
    fi
    sleep 30
  done
}

step() {
  local name=$1; shift
  [ -f "$LOGS/$name.ok" ] && return 0
  for attempt in 1 2 3; do
    while [ -f "$ROOT/HOLD" ]; do sleep 30; done
    reserve "$name"
    echo "RUN $name attempt $attempt $(date +%T)" >> "$ST"
    if ( cd "$SNAP" && ${STEP_TIMEOUT:+timeout "$STEP_TIMEOUT"} "$PY" -u -B "$@" > "$LOGS/$name.attempt$attempt.log" 2>&1 ); then
      rm -f "$SLOT"
      echo "OK $name $(date +%T)" >> "$ST"; touch "$LOGS/$name.ok"; return 0
    fi
    rm -f "$SLOT"
    echo "FAIL $name attempt $attempt $(date +%T)" >> "$ST"
    sleep 20
  done
  echo "STOPPED $name" >> "$ST"
  return 0
}

halves() {      # halves <arm> [generator]: the two halves of one arm, side by side when the protocol says so
  local arm=$1 extra=()
  [ -n "${2:-}" ] && extra=(--generator "$2")
  if [ "$PAR" = "True" ]; then
    step "${arm}_state0" $E/scene_run.py state "$PROTO" --arm "$arm" --half 0 ${extra[@]+"${extra[@]}"} &
    local p0=$!
    # the layout of the arm is decided once and cached by the first half
    while [ ! -f "$OUT/${SCENE}_${arm}_layout.pt" ] && kill -0 $p0 2>/dev/null; do sleep 5; done
    sleep 15
    step "${arm}_state1" $E/scene_run.py state "$PROTO" --arm "$arm" --half 1 ${extra[@]+"${extra[@]}"} &
    local p1=$!
    wait $p0 $p1 || true
  else
    step "${arm}_state0" $E/scene_run.py state "$PROTO" --arm "$arm" --half 0 ${extra[@]+"${extra[@]}"}
    step "${arm}_state1" $E/scene_run.py state "$PROTO" --arm "$arm" --half 1 ${extra[@]+"${extra[@]}"}
  fi
  step "${arm}_score" $E/scene_run.py score "$PROTO" --arm "$arm"
  [ -n "$SPLIT_SPP" ] && step "${arm}_score_split" $E/score_split.py "$PROTO" --arm "$arm"
  return 0
}

E=experiments/coflo140
step unittest -W ignore -m unittest tests.test_coflo_layout tests.test_coflo_surfaces tests.test_coflo_mesh_carrier \
  tests.test_coflo_transport_b1 tests.test_coflo_transport_b2 tests.test_coflo_scene_state
[ -f "$LOGS/unittest.ok" ] || { echo "ABORT unit tests of the snapshot fail $(date +%T)" >> "$ST"; kill $MON 2>/dev/null; rm -f ${MINE:+"$MINE"}; exit 1; }
[ "$CARRIER" = "True" ] && step carrier $E/carrier_check.py "$SCENE" --patch-size "$PSIZE" ${BUDGET:+--surface-budget "$BUDGET"} --tag _carrier --out "$OUT"
step reference $E/reference.py "$SCENE" --depth "$DEPTH" --spp "$SPP" --seed "$RSEED" --patch-size "$PSIZE" --out "$OUT"
[ -n "$SPLIT_SPP" ] && step reference_split $E/reference_split.py "$SCENE" --depth "$DEPTH" --spp "$SPLIT_SPP" --seed "$SPLIT_SEED" --patch-size "$PSIZE" --out "$OUT"
halves oracle
gate "$AFTER_TRAIN"
step train_probe $E/scene_train.py "$PROTO" --arm family --probe "$PROBE"
step train $E/scene_train.py "$PROTO" --arm family
GEN=$OUTREL/${SCENE}_family_generator.pt
if [ -f "$SNAP/$GEN" ]; then
  halves family "$GEN"
else
  echo "NO_GENERATOR the family arm runs without the Global tail $(date +%T)" >> "$ST"
  halves family
fi
kill $MON 2>/dev/null || true
rm -f ${MINE:+"$MINE"}
echo "DONE $(date -Is)" >> "$ST"
