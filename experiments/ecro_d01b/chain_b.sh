#!/bin/bash
# WL119B (D01B) single detached server chain: Stage A/B -> C -> D -> E with the frozen automatic decisions of protocol/d01b.json.
# One chain covers every step; the session only watches ROOT/chain.log.
#   bash chain_b.sh ROOT [SCALE] [DEV]
#     SCALE  divides every sample budget (development only; the frozen run uses 1); an integer 1..40 (above 40 the fit tags
#            k{steps // 1000} of two ladder rungs collide); recorded in ROOT/SCALE on the first start: a resume must pass the same SCALE
#     DEV    1 = development run (short fit ladder); never set for evidence
# Markers: ROOT/ALLDONE on completion, ROOT/FAILED (with the line) on any error; ROOT/STOP_<stage> records a rule-based stop. Every
# (re)start removes old ALLDONE / FAILED / STOP_* markers: the stops are derived again from the persisted stage outputs.
# A refused start (invalid SCALE, or a SCALE different from ROOT/SCALE) only logs REFUSED and exits 1; ROOT is left unchanged.
set -E -o pipefail
ROOT=$1; SCALE=${2:-1}; DEV=${3:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$ROOT"
LOG=$ROOT/chain.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
refuse() { log "REFUSED: $*"; echo "chain_b.sh: refused: $*" >&2; exit 1; }
case "$SCALE" in ''|*[!0-9]*) refuse "SCALE '$SCALE' is not a positive integer";; esac
if [ "$SCALE" -lt 1 ] || [ "$SCALE" -gt 40 ]; then refuse "SCALE $SCALE outside 1..40 (fit tags of two ladder rungs would collide above 40)"; fi
if [ -e "$ROOT/SCALE" ] && [ "$(cat "$ROOT/SCALE")" != "$SCALE" ]; then
  refuse "SCALE $SCALE differs from this ROOT's recorded SCALE $(cat "$ROOT/SCALE") (a resume must use the same budgets)"
fi
CPOST=
on_err() {  # $1: failing line; a background Cpost that still runs is waited for first (no orphan beside a restarted chain)
  log "FAILED at line $1"
  if [ -n "${CPOST:-}" ] && kill -0 "$CPOST" 2>/dev/null; then
    log "waiting for the background Cpost stage (pid $CPOST) before writing FAILED"; wait "$CPOST" 2>/dev/null || true
  fi
  echo "line $1" > "$ROOT/FAILED"; kill $GPUMON 2>/dev/null || true; exit 1
}
trap 'on_err $LINENO' ERR
rm -f "$ROOT/FAILED" "$ROOT/ALLDONE" "$ROOT"/STOP_*
if [ ! -e "$ROOT/SCALE" ]; then
  echo "$SCALE" > "$ROOT/SCALE.tmp"
  mv "$ROOT/SCALE.tmp" "$ROOT/SCALE"
fi
cd "$HERE"
unset D01B_LADDER_SCALE
export D01_LOOP_RECORD=1 D01_VARIANT=cuda_ad_rgb
log "START root=$ROOT scale=$SCALE dev=$DEV commit=$(cat ../../COMMIT 2>/dev/null || echo none) host=$(hostname)"
log "env: $($PY -c 'import mitsuba as mi; mi.set_variant("cuda_ad_rgb"); import drjit, torch, numpy, scipy; print("mitsuba", mi.__version__, "drjit", drjit.__version__, "torch", torch.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__)' 2>&1 | tail -1) gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
# the WL119A run root is read-only input: record its file hashes once (verified again by verdicts_d01b.py); the list is written to a
# temporary file and moved into place only when complete (a failed or killed hashing run leaves no partial list behind)
if [ ! -e "$ROOT/wl119a_sha256.txt" ]; then
  (cd -P "$ROOT/wl119a" && find . -type f \( -name '*.npz' -o -name '*.npy' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum) > "$ROOT/wl119a_sha256.txt.tmp"
  mv "$ROOT/wl119a_sha256.txt.tmp" "$ROOT/wl119a_sha256.txt"
  log "wl119a hashes: $(wc -l < "$ROOT/wl119a_sha256.txt") files"
fi
# Stage 0 (re-analysis of existing WL119A data, computed before the freeze) is a protocol input
cp -n protocol/stage0.json "$ROOT/stage0.json"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$ROOT/gpu.csv" 2>&1 &
GPUMON=$!
export OMP_NUM_THREADS=4
# torch allocator: expandable segments keep the reserved pool close to the allocated memory (Dr.Jit shares the GPU)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# development: the fit ladder uses steps / SCALE (plan_b.py) and analyzeE_b.py must read the same tags
if [ "$SCALE" != "1" ]; then export D01B_LADDER_SCALE=$SCALE; fi

stage() {   # stage NAME NPROC: plan + run the job file
  log "stage $1 plan"
  $PY plan_b.py "$ROOT" "$1" "$SCALE" >> "$LOG" 2>&1
  log "stage $1 run nproc=$2 jobs=$(grep -c . "$ROOT/plans/$1.jobs" || true)"
  if [ -s "$ROOT/plans/$1.jobs" ]; then $PY jobs_b.py "$ROOT/plans/$1.jobs" "$2" "$ROOT/jobs.log"; fi
  log "stage $1 done"
}
get() {     # get FILE PYEXPR  -> prints the value of json.load(FILE)PYEXPR
  $PY -c "import json; print(json.load(open('$1'))$2)"
}
stop() { log "STOP $1: $2"; echo "$2" > "$ROOT/STOP_$1"; }
finish() {  # final scoped verdicts (also after a rule-based stop), then the completion marker
  $PY verdicts_d01b.py "$ROOT" >> "$LOG" 2>&1 || log "verdicts_d01b.py failed (the stages above are complete)"
  log ALLDONE; touch "$ROOT/ALLDONE"; kill $GPUMON 2>/dev/null || true; exit 0
}

# ---------------------------------------------------------------- Stage A / B (ownership tags, references, LOW burden, lens maps)
stage A0 4
stage A 6
$PY analyzeA_b.py "$ROOT" >> "$LOG" 2>&1
$PY analyzeB_b.py "$ROOT" >> "$LOG" 2>&1
log "A: $(get $ROOT/A/stageA.json "['summary']") B: $(get $ROOT/B/stageB.json "['summary']")"

# ---------------------------------------------------------------- Stage C (source information sufficiency, excursion attribution)
stage C0 3
stage Csrc 1
stage Cmisc 3
# Cpost is CPU only (ridge fits, collision LPs); it runs in the background beside the Stage D tables and probes (GPU), which read no
# Stage C output. The background stage has its own ERR trap (it only logs: no FAILED marker, the GPU monitor keeps running); a Cpost
# failure fails the chain at the wait (ERR trap of the main chain).
( trap 'log "Cpost failed at line $LINENO (the chain fails at the wait)"; exit 1' ERR; stage Cpost 4 ) &
CPOST=$!
stage D 4
stage Dpr 6
stage Dho 5            # held-out replication of the table attribution (descriptive; l128 / l129, V0 / ZC)
wait $CPOST; CPOST=
stage Cver 4
$PY analyzeC_b.py "$ROOT" >> "$LOG" 2>&1
log "C: $(get $ROOT/C/stageC.json "['summary']")"

# ---------------------------------------------------------------- Stage D (output representation attribution; tables and probes above)
$PY analyzeD_b.py "$ROOT" select >> "$LOG" 2>&1
if [ "$(get $ROOT/D/stageD.json "['need_conditional_views']")" = "True" ]; then
  log "D: conditional candidates needed"
  stage Dpr 6
  $PY analyzeD_b.py "$ROOT" select >> "$LOG" 2>&1
fi
if [ "$(get $ROOT/D/stageD.json "['contract_ok']")" != "True" ]; then
  stop D "Stage D contract failed ($(get $ROOT/D/stageD.json ".get('contract_fail_reason', 'v_pt contract / table semantics')")): Stage D not interpretable"
else
  for attempt in 1 2; do
    if [ "$(get $ROOT/D/stageD.json "['selection'].get('candidate') is not None")" != "True" ]; then break; fi
    stage Dval 5
    stage Dval2 5
    $PY analyzeD_b.py "$ROOT" validate >> "$LOG" 2>&1
    if [ "$(get $ROOT/D/stageD.json "['validation_done']")" = "True" ]; then break; fi
  done
fi
log "D: $(get $ROOT/D/stageD.json "['summary']")"

# ---------------------------------------------------------------- Stage E (existing factorization at fixed geometry; adaptive ladder)
stage E0 1
if [ "$(get $ROOT/E/equiv.json "['pass']")" != "True" ]; then stop E "operator equivalence gate failed"; finish; fi
$PY analyzeE_b.py "$ROOT" ladder >> "$LOG" 2>&1
NSTEP=0
while [ "$(get $ROOT/E/ladder_next.json "['fits'].__len__()")" != "0" ]; do
  NSTEP=$((NSTEP + 1))
  log "E ladder step $NSTEP: $(get $ROOT/E/ladder_next.json "['why']")"
  stage Efit 2          # fits are GPU-bound (single fit ~85-90 %; 4 / 6 concurrent fits gave no throughput gain in the probe)
  $PY analyzeE_b.py "$ROOT" ladder >> "$LOG" 2>&1
  # the ladder needs at most 9 steps (orc1a 3 + orcF 3 + orcFG 3): reaching 12 means it did not terminate (a defect) -> stop E
  if [ $NSTEP -ge 12 ]; then stop E "ladder step cap (12) reached without termination"; finish; fi
done
stage Ecam 6
$PY analyzeE_b.py "$ROOT" final >> "$LOG" 2>&1
log "E: $(get $ROOT/E/stageE.json "['summary']")"
# Stage F: predeclared not admitted from existing data (protocol); Stage G: conditional -> owner decision marker
if [ "$(get $ROOT/E/stageE.json "['G_triggered']")" = "True" ]; then stop G "lens factorization transfer triggered: new lens C2 data and lens-layout fits are a substantial new training commitment (owner decision)"; fi
finish
