#!/usr/bin/env bash
# WL114C server chain (LabServer69; detached with setsid; resumable): tests -> VDEN seed pairs 10202 / 10203 / 10208 (both arms of a
# pair concurrently, 2 GPU processes) -> stability gate -> predeclared VLR fallback set only if VDEN is UNSTABLE -> done marker.
# A run that dies (e.g. OOM beside another project's job) is retried up to 3 times and resumes from its last 2,000-step checkpoint.
set -u
B=$HOME/rest_wl114c; C=$B/repo/experiments/ecro_lr3_114c; D=$HOME/rest_wl114b/data_lr3/data
AUX=$B/aux114c.npz; MAN=$B/data_manifest.json; V0=$HOME/rest_wl114b/results/steps_D6_10202_V0.jsonl
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
R=$B/results; mkdir -p $R/logs
export PYTHONUNBUFFERED=1
log() { echo "$* $(date -u +%FT%TZ)" >> $R/logs/chain.log; }
log "chain114c start"
cd $C
if [ ! -f $R/tests.ok ]; then
  if $PY -B test114c.py $D $AUX $MAN $R/tests $V0 > $R/logs/tests.log 2>&1 && grep -q '"all_ok": true' $R/tests/tests114c.json; then
    touch $R/tests.ok; log "tests ok"
  else
    log "TESTS_FAILED"; exit 1
  fi
fi
train_one() {   # recipe depth seed
  local o=$R/$1/${2}_$3
  [ -f $o/training.json ] && return 0
  for attempt in 1 2 3; do
    timeout 14400 $PY -B train114c.py $D $AUX $o $2 $3 $1 >> $R/logs/train_$1_$2_$3.log 2>&1 && return 0
    log "run $1 $2 $3 attempt $attempt failed rc=$?"; sleep 60
  done
  return 1
}
run_set() {     # recipe
  for s in 10202 10203 10208; do
    train_one $1 D6 $s & local pa=$!
    train_one $1 F $s & local pb=$!
    wait $pa; wait $pb
    log "$1 pair $s done"
  done
}
run_set VDEN
$PY -B gate114c.py $R VDEN > $R/logs/gate_VDEN.log 2>&1
log "gate VDEN $(cat $R/logs/gate_VDEN.log | head -c 400)"
if grep -q '"recipe_STABLE": false' $R/gate_VDEN.json; then
  log "VDEN UNSTABLE -> predeclared fallback VLR"
  run_set VLR
  $PY -B gate114c.py $R VLR > $R/logs/gate_VLR.log 2>&1
  log "gate VLR $(cat $R/logs/gate_VLR.log | head -c 400)"
fi
log "CHAIN114C_DONE"
