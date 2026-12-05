#!/bin/bash
# WL119B (D01B) development only: functional test of the Stage D validation path (never evidence). A completed development root DEV
# (whose candidates were all INADEQUATE, so its chain never validated) is mirrored into R (A / B / C / E linked read-only, D copied);
# the current analyzeD_b.py select runs on the copy, the selection is forced (dev_forcesel_b.py), and the chain's validation loop
# (Dval -> Dval2 -> analyzeD_b.py validate, two attempts) runs at budget scale S (S = 4: 128 spp, >= 2 launches per seed, so the launch
# jackknife with the table-replica term is exercised).
#   bash devval_b.sh DEV R [S]
set -E -o pipefail
DEV=$1; R=$2; S=${3:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
LOG=$R/devval.log
mkdir -p "$R"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trap 'log "FAILED at line $LINENO"; echo "line $LINENO" > "$R/FAILED"; exit 1' ERR
rm -f "$R/FAILED" "$R/DEVVALDONE"
for d in A B C E; do ln -sfn "$DEV/$d" "$R/$d"; done
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
echo "$S" > "$R/SCALE"
rm -rf "$R/D"
cp -r "$DEV/D" "$R/D"
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 D01_LOOP_RECORD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log "START dev=$DEV scale=$S"
$PY analyzeD_b.py "$R" select >> "$LOG" 2>&1
log "select (current code) done"
$PY dev_forcesel_b.py "$R" coarse_m4 spr_m16 >> "$LOG" 2>&1
get() { $PY -c "import json; print(json.load(open('$1'))$2)"; }
for attempt in 1 2; do
  if [ "$(get "$R/D/stageD.json" "['selection'].get('candidate') is not None")" != "True" ]; then break; fi
  log "attempt $attempt: $(get "$R/D/stageD.json" "['selection']['candidate']")"
  $PY plan_b.py "$R" Dval "$S" >> "$LOG" 2>&1
  $PY jobs_b.py "$R/plans/Dval.jobs" 3 "$R/jobs.log"
  $PY plan_b.py "$R" Dval2 "$S" >> "$LOG" 2>&1
  $PY jobs_b.py "$R/plans/Dval2.jobs" 3 "$R/jobs.log"
  $PY analyzeD_b.py "$R" validate >> "$LOG" 2>&1
  if [ "$(get "$R/D/stageD.json" "['validation_done']")" = "True" ]; then break; fi
done
log "D: $(get "$R/D/stageD.json" "['summary']")"
log DEVVALDONE
touch "$R/DEVVALDONE"
