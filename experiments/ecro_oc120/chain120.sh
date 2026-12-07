#!/bin/bash
# WL120 (OCQ v1) single detached server chain: Stage B (contract tests) -> correspondence maps -> gated camera passes -> GATE1 (frozen
# rules: STOP_B / STOP_INPUT stop the chain; STOP_MAP stops the compressed maps as candidates only) -> remaining camera passes, new
# references, E1 -> costs (alone on the GPU) -> final analysis + figures + raw-result hashes.  One chain covers every step; the session
# only watches ROOT/chain.log.  Start it detached in its own process group:
#     setsid nohup bash chain120.sh ROOT [SCALE] [DEV] > ROOT.out 2>&1 < /dev/null &
#     SCALE  divides the camera-pass / reference sample budgets (development only); recorded in ROOT/SCALE
#     DEV    1 = development seeds and lights (OC120_DEV=1); 0 = evidence (requires SCALE 1); recorded in ROOT/DEV
# A restart with a different SCALE or DEV is refused; a second chain on the same ROOT is refused (flock ROOT/.lock).  With DEV 0 the
# deployed code must match protocol/oc120.json (code_sha256, re-checked before every stage) and the read-only inputs their protocol
# sha256.  Markers: ROOT/ALLDONE on completion, ROOT/FAILED (with the reason) on any error, a failed final analysis or a termination
# signal, ROOT/REFUSED on a refusal, ROOT/STOP_<rule> for a rule-based stop.  Every (re)start removes ALLDONE / FAILED / REFUSED.
# Long steps run in the background with `wait`, so a TERM / HUP / INT is handled at once and stops the whole process group.
set -E -o pipefail
ROOT=$(realpath -m "$1"); SCALE=${2:-1}; DEV=${3:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$ROOT"
LOG=$ROOT/chain.log
GPUMON=
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
refuse() { log "REFUSED: $*"; echo "$*" > "$ROOT/REFUSED"; echo "chain120.sh: refused: $*" >&2
           if [ -n "$GPUMON" ]; then kill "$GPUMON" 2>/dev/null || true; fi; exit 1; }
exec 9>"$ROOT/.lock"
# a second launch on a live ROOT is refused without touching its markers or its log
flock -n 9 || { echo "chain120.sh: refused, ROOT left untouched: another chain holds $ROOT/.lock" >&2; exit 1; }
case "$SCALE" in ''|*[!0-9]*) refuse "SCALE '$SCALE' is not a positive integer";; esac
[ "$SCALE" -ge 1 ] && [ "$SCALE" -le 64 ] || refuse "SCALE $SCALE outside 1..64"
case "$DEV" in 0|1) ;; *) refuse "DEV '$DEV' is not 0 or 1";; esac
[ "$DEV" = 1 ] || [ "$SCALE" = 1 ] || refuse "evidence runs (DEV 0) use the frozen budget: SCALE must be 1"
if [ -e "$ROOT/SCALE" ] && [ "$(cat "$ROOT/SCALE")" -ne "$SCALE" ]; then refuse "SCALE $SCALE differs from the recorded $(cat "$ROOT/SCALE")"; fi
if [ -e "$ROOT/DEV" ] && [ "$(cat "$ROOT/DEV")" != "$DEV" ]; then refuse "DEV $DEV differs from the recorded $(cat "$ROOT/DEV")"; fi
on_err() { log "FAILED at line $1"; echo "line $1" > "$ROOT/FAILED"; [ -n "$GPUMON" ] && kill $GPUMON 2>/dev/null; exit 1; }
on_term() { log "TERMINATED by a signal: the process group is stopped"; echo "terminated" > "$ROOT/FAILED"; trap - TERM HUP INT
            [ -n "$GPUMON" ] && kill $GPUMON 2>/dev/null; kill -TERM 0 2>/dev/null; exit 143; }
trap 'on_err $LINENO' ERR
trap on_term TERM HUP INT
rm -f "$ROOT/FAILED" "$ROOT/ALLDONE" "$ROOT/REFUSED"
[ -e "$ROOT/SCALE" ] || { echo "$SCALE" > "$ROOT/SCALE.tmp"; mv "$ROOT/SCALE.tmp" "$ROOT/SCALE"; }
[ -e "$ROOT/DEV" ] || { echo "$DEV" > "$ROOT/DEV.tmp"; mv "$ROOT/DEV.tmp" "$ROOT/DEV"; }
cd "$HERE"
export OC120_DEV=$DEV D01_LOOP_RECORD=1 D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { "$@" 9>&- & wait $!; }          # a long step in the background (the lock fd closed in the child): signals are handled at once
COMMIT=$(cat ../../COMMIT 2>/dev/null || echo none)
PROTO_SHA=$(sha256sum protocol/oc120.json 2>/dev/null | cut -c1-64 || true)
log "START root=$ROOT scale=$SCALE dev=$DEV commit=$COMMIT protocol_sha256=${PROTO_SHA:-none} host=$(hostname)"
ENVS=$($PY -c 'import mitsuba as mi; mi.set_variant("cuda_ad_rgb"); import drjit, torch, numpy, scipy; print("mitsuba", mi.__version__, "drjit", drjit.__version__, "torch", torch.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__)' 2>&1 | tail -1 || true)
GPUS=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1 || true)
log "env: $ENVS gpu: $GPUS"
INPUTS="$HOME/rest_d01/primary/C/exc.npz $HOME/rest_d01b/primary/C/f1exact_sph_L1.npz $HOME/rest_d01b/primary/C/f1exact_lens_L1.npz \
$HOME/rest_d01b/primary/C/dict_sph.npz $HOME/rest_d01b/primary/C/chain_sph_L1_s1191460001.npz $HOME/rest_d01b/primary/C/op_sph_coarse_in_coarse_m1.npz"
verify_frozen() {   # DEV 0: the code (and, with 'inputs', the read-only inputs) must match protocol/oc120.json
  [ "$DEV" = 0 ] || return 0
  [ -e protocol/oc120.json ] || refuse "protocol/oc120.json missing (evidence runs need the frozen protocol)"
  local chk
  chk=$(INPUTS="$INPUTS" WHAT="$1" $PY - 9>&- <<'PYEOF' || true
import hashlib, json, os
from pathlib import Path
P = json.loads(Path('protocol/oc120.json').read_text(encoding='utf-8'))
h = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
bad = [n for n, v in P['code_sha256'].items() if h(n) != v]
bad += [n for n, v in P['imported_code_sha256'].items() if h(Path('..') / n) != v]
if os.environ.get('WHAT') == 'inputs':
    exp = P.get('inputs_sha256') or {}
    for f in os.environ['INPUTS'].split():
        name = '/'.join(Path(f).parts[-4:])
        raw = hashlib.sha256(Path(f).read_bytes()).hexdigest() if Path(f).exists() else 'missing'
        if exp.get(name) != raw:
            bad.append(name)
print('OK' if not bad else 'MISMATCH ' + ' '.join(bad))
PYEOF
)
  [ "$chk" = OK ] || refuse "frozen check failed ($1): $chk"
}
verify_frozen inputs
[ "$DEV" = 0 ] && log "code and read-only inputs verified against protocol/oc120.json"
# read-only inputs: the WL119A run root (EXC matrix) and the WL119B Stage C files used by E1; hashed into the run root as well
[ -e "$ROOT/wl119a" ] || ln -s ~/rest_d01/primary "$ROOT/wl119a"
if [ ! -e "$ROOT/inputs_sha256.txt" ]; then
  sha256sum $INPUTS > "$ROOT/inputs_sha256.txt.tmp"
  mv "$ROOT/inputs_sha256.txt.tmp" "$ROOT/inputs_sha256.txt"
  log "inputs hashed: $(wc -l < "$ROOT/inputs_sha256.txt") files"
else
  sha256sum -c --quiet "$ROOT/inputs_sha256.txt" >> "$LOG" 2>&1 || refuse "read-only inputs differ from ROOT/inputs_sha256.txt"
  log "inputs verified against ROOT/inputs_sha256.txt"
fi
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 5 >> "$ROOT/gpu.csv" 2>&1 9>&- &
GPUMON=$!

stage() {   # stage NAME NPROC: plan + run the job file (the runner schedules by an estimated GPU-memory budget and times jobs out)
  verify_frozen code
  log "stage $1 plan"
  $PY plan120.py "$ROOT" "$1" "$SCALE" >> "$LOG" 2>&1
  log "stage $1 run nproc=$2 jobs=$(grep -c . "$ROOT/plans/$1.jobs" || true)"
  if [ -s "$ROOT/plans/$1.jobs" ]; then run $PY runner120.py "$ROOT/plans/$1.jobs" "$2" "$ROOT/jobs.log"; fi
  log "stage $1 done"
}
get() { $PY -c "import json; print(json.load(open('$1'))$2)" 2>&1 || true; }
finish() {
  verify_frozen code
  rm -f "$ROOT/analysis.json" "$ROOT/verdicts.json"
  if ! run $PY analyze120.py "$ROOT" final >> "$LOG" 2>&1; then
    log "FAILED: the final analysis failed (the stages above are complete)"; echo "final analysis failed" > "$ROOT/FAILED"
    kill $GPUMON 2>/dev/null || true; exit 1
  fi
  if [ -e fig120.py ]; then run $PY fig120.py "$ROOT" >> "$LOG" 2>&1 || log "fig120 failed"; fi
  (cd "$ROOT" && find . -type f ! -name 'gpu.csv' ! -name 'chain.log' ! -name 'jobs.log' ! -name '.lock' ! -name 'raw_results_sha256*' \
     ! -path './figs/*' -print0 | sort -z | xargs -0 sha256sum) > "$ROOT/raw_results_sha256_labserver69.txt.tmp" 2>/dev/null || true
  mv "$ROOT/raw_results_sha256_labserver69.txt.tmp" "$ROOT/raw_results_sha256_labserver69.txt"
  log ALLDONE; touch "$ROOT/ALLDONE"; kill $GPUMON 2>/dev/null || true; exit 0
}

# ---------------------------------------------------------------- Stage B: contract tests (a failure stops the candidate: STOP_B)
stage B 1
if [ "$(get "$ROOT/B/contract.json" "['all_pass']")" != "True" ]; then
  log "STOP_B: contract tests failed"; echo "contract tests failed" > "$ROOT/STOP_B"
  run $PY analyze120.py "$ROOT" gate1 >> "$LOG" 2>&1 || true
  finish
fi
log "contract groups: sphere $(get "$ROOT/B/contract.json" "['pass_sphere']") lens $(get "$ROOT/B/contract.json" "['pass_lens']") slab $(get "$ROOT/B/contract.json" "['pass_slab']")"
# ---------------------------------------------------------------- correspondence maps (canonical poses and the reuse-control rebuilds)
stage M 2
# ---------------------------------------------------------------- gated sphere views and GATE1
stage D1 6
run $PY analyze120.py "$ROOT" gate1 >> "$LOG" 2>&1
log "GATE1: stops $(get "$ROOT/GATE1.json" "['stops']") H_MAP $(get "$ROOT/GATE1.json" "['H_MAP']") input $(get "$ROOT/GATE1.json" "['input']") l* $(get "$ROOT/GATE1.json" "['l_star']")"
if [ -e "$ROOT/STOP_B" ] || [ -e "$ROOT/STOP_INPUT" ]; then log "stopped by GATE1: $(cat "$ROOT"/STOP_B "$ROOT"/STOP_INPUT 2>/dev/null | head -c 300 || true)"; finish; fi
# ---------------------------------------------------------------- remaining views (lens, null, slab, IOR, reuse, external), references, E1
stage D2 6
# ---------------------------------------------------------------- costs (alone on the GPU)
stage E 1
finish
