#!/bin/bash
# WL119A (D01) single detached server chain: Stage A -> B tests -> C1 -> C2 -> D -> E with the frozen automatic decisions of
# protocol/d01.json. One chain covers every remaining step; the session only watches ROOT/chain.log.
#   bash chain_d01.sh ROOT [SCALE] [DEV]
#     SCALE  divides every sample budget (development only; the frozen run uses 1)
#     DEV    1 = development run (short fits / training, truncated Stage D splits, Stage E forced); never set for evidence
# Markers: ROOT/ALLDONE on completion, ROOT/FAILED (with the line) on any error; ROOT/STOP_<stage> records a rule-based stop.
set -E -o pipefail
ROOT=$1; SCALE=${2:-1}; DEV=${3:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$ROOT"
LOG=$ROOT/chain.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trap 'log "FAILED at line $LINENO"; echo "line $LINENO" > "$ROOT/FAILED"; kill $GPUMON 2>/dev/null; exit 1' ERR
cd "$HERE"
# development switches are set only by DEV=1 below and never inherited from the launching shell; the tracer settings of the frozen run
# on LabServer69 are explicit (recorded loops on, cuda_ad_rgb)
unset D01_DEV_STEPS D01_DEV_DSPLIT D01_DEV_FORCE_E
export D01_LOOP_RECORD=1 D01_VARIANT=cuda_ad_rgb
log "START root=$ROOT scale=$SCALE dev=$DEV commit=$(cat ../../COMMIT 2>/dev/null || echo none) host=$(hostname)"
log "env: $($PY -c 'import mitsuba as mi; mi.set_variant("cuda_ad_rgb"); import drjit, torch, numpy; print("mitsuba", mi.__version__, "drjit", drjit.__version__, "torch", torch.__version__, "numpy", numpy.__version__)' 2>&1 | tail -1) gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$ROOT/gpu.csv" 2>&1 &
GPUMON=$!
export OMP_NUM_THREADS=4
C2STEPS=0; DSTEPS=0
if [ "$DEV" = "1" ]; then export D01_DEV_DSPLIT="24,12,4,4" D01_DEV_FORCE_E=1; C2STEPS=3000; DSTEPS=300; fi
log "D01 environment: $(env | grep '^D01_' | sort | tr '\n' ' ' || true)"

stage() {   # stage NAME NPROC: plan + run the job file
  log "stage $1 plan"
  $PY plan_d01.py "$ROOT" "$1" "$SCALE" >> "$LOG" 2>&1
  log "stage $1 run nproc=$2"
  $PY jobs_d01.py "$ROOT/plans/$1.jobs" "$2" "$ROOT/jobs.log"
  log "stage $1 done"
}
get() {     # get FILE PYEXPR  -> prints the value of json.load(FILE)PYEXPR
  $PY -c "import json; print(json.load(open('$1'))$2)"
}
stop() { log "STOP $1: $2"; echo "$2" > "$ROOT/STOP_$1"; }
finish() {  # final scoped verdicts (also after a rule-based stop), then the completion marker
  $PY verdicts_d01.py "$ROOT" >> "$LOG" 2>&1 || log "verdicts_d01.py failed (the stages above are complete)"
  log ALLDONE; touch "$ROOT/ALLDONE"; kill $GPUMON 2>/dev/null; exit 0
}

# ---------------------------------------------------------------- Stage A (references, decompositions, B arm, deployable LOW)
stage A 4
$PY analyzeA_d01.py "$ROOT" >> "$LOG" 2>&1
log "A decisions: $(get $ROOT/A/stageA_decisions.json "['C0']")"
# ---------------------------------------------------------------- Stage B focused tests (rough BSDF: new scope; smooth: XDT stack check)
mkdir -p "$ROOT/B"
$PY testsB_d01.py "$ROOT/B" >> "$LOG" 2>&1
(cd ../ecro_diel_xdt && $PY tracer_xdt.py tests "$ROOT/B/xdt_smooth_tests" >> "$LOG" 2>&1)
log "B tests done"
# gate to Stage C: complete estimator qualified on S and O (V0) and the workload qualified (C0)
GATE=$($PY -c "
import json; d=json.load(open('$ROOT/A/stageA_decisions.json'))
ok = d['Q_qualified']['S_V0'] and d['Q_qualified']['O_V0'] and d['references_qualified']['S_V0'] and d['references_qualified']['O_V0'] and d['C0']['workload_qualified']
print(int(bool(ok)))")
if [ "$GATE" != "1" ]; then stop C "estimator / reference / workload gate failed (Stage A decisions)"; finish; fi

# ---------------------------------------------------------------- Stage C1 (oracle output representation; layout rule)
stage C1 4
stage C1ro 4
$PY analyzeC_d01.py "$ROOT" C1 >> "$LOG" 2>&1
log "C1 layout: $(get $ROOT/C/stageC1.json "['decisions']['layout']")"
# ---------------------------------------------------------------- Stage C2 (existing factorization on the ECRO layout + source encoding;
# the SPR layout in addition when C1 selected it)
stage C2data 4
if [ "$DEV" = "1" ]; then export D01_DEV_STEPS=$C2STEPS; fi
stage C2fit 4
$PY analyzeC_d01.py "$ROOT" C2 >> "$LOG" 2>&1
if [ "$(get $ROOT/C2F/stageC2.json "['decisions']['EXC_trigger']")" = "True" ]; then
  log "EXC triggered (ECRO layout)"
  stage C2exc 3
  $PY analyzeC_d01.py "$ROOT" C2 >> "$LOG" 2>&1
fi
stage C2ro 4
unset D01_DEV_STEPS
$PY analyzeC_d01.py "$ROOT" C2 >> "$LOG" 2>&1
ADMIT=$($PY -c "
import json; a=json.load(open('$ROOT/C/stageC1.json'))['decisions']; b=json.load(open('$ROOT/C2F/stageC2.json'))['decisions']
print(int(bool(a['C1_admits_D'] and b['C2_admits_D'])))")
if [ "$DEV" = "1" ]; then ADMIT=1; log "DEV: Stage D forced"; fi
log "Stage D admitted: $ADMIT"
if [ "$ADMIT" != "1" ]; then stop D "not admitted by the frozen C1 / C2 rules"; finish; fi

# ---------------------------------------------------------------- Stage D (learned feasibility)
stage Ddata 4
if [ "$DEV" = "1" ]; then export D01_DEV_STEPS=$DSTEPS; fi
stage Dtrain 2
unset D01_DEV_STEPS
stage Dexport 2
stage Dro 4
$PY analyzeC_d01.py "$ROOT" D >> "$LOG" 2>&1
NE=$(get $ROOT/D/stageD.json "['decisions']['E_tags'].__len__()")
log "Stage E tags: $NE"
if [ "$NE" = "0" ]; then stop E "no learned candidate passed the frozen Stage D criteria"; finish; fi

# ---------------------------------------------------------------- Stage E (frozen-checkpoint dynamic sequence)
stage Edata 4
stage Eexport 1
stage Ero 4
$PY analyzeC_d01.py "$ROOT" E >> "$LOG" 2>&1
finish
