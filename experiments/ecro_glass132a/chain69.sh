#!/usr/bin/env bash
# WL132A chain on LabServer69 (detached; needs no session):
#   12 training items -> 300-step look at the learning curve (OUT/look) -> all items -> 3,000-step training -> references -> H2 frames
# Every stage skips finished files, so the script can be started again after an interruption.
set -uo pipefail
. "$(dirname "$0")/env69.sh"
cd "$D"
ST=$R/status; LOG=$R/logs/chain.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG" > /dev/null; echo "$* $(date '+%F %T')" > "$ST"; }
shards() {   # split first last : 4 concurrent generators, restarted on failure (finished items are skipped)
  local p=() j
  for j in 0 1 2 3; do
    ( for try in 1 2 3 4 5; do $PY -B data132a.py items "$R/data" "$1" "$(($2 + j)):$3:4" >> "$R/logs/data_$1_$j.log" 2>&1 && exit 0; sleep 20; done; exit 1 ) & p+=($!)
    sleep 5
  done
  local rc=0; for j in "${p[@]}"; do wait "$j" || rc=1; done; return $rc
}
fail() { say "FAILED $*"; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 >> "$R/logs/gpu.csv" & GP=$!
trap 'kill $GP 2>/dev/null' EXIT
say "RUNNING data_first12"
shards train 0 12 || fail data_first12
if [ ! -f "$R/look/DONE" ]; then
  say "RUNNING look_300_steps"
  $PY -B train132a.py train "$R/data" "$R/look" --stop-at 300 --items 12 >> "$R/logs/look.log" 2>&1; echo "rc $?" > "$R/look/DONE"
fi
say "RUNNING data_rest"
shards train 0 128 || fail data_train
shards val 0 8 || fail data_val
[ "$(ls "$R"/data/train/g???.pt | wc -l)" = 128 ] && [ "$(ls "$R"/data/val/g???.pt | wc -l)" = 8 ] || fail data_count
while [ -f "$R/HOLD" ]; do say "HOLD before_training"; sleep 30; done
say "RUNNING training"
for try in 1 2 3; do
  [ -f "$R/train/training.json" ] && break
  $PY -B train132a.py train "$R/data" "$R/train" --steps 3000 --seed 13201 >> "$R/logs/train.log" 2>&1 || sleep 20
done
[ -f "$R/train/training.json" ] || fail training
say "RUNNING render_h2"
$PY -B render132a.py h2 "$R/data" "$R/train/model.pt" "$R/frames" 1024 >> "$R/logs/render.log" 2>&1 || fail render_h2
say "RUNNING render_reference"
$PY -B render132a.py ref "$R/data" "$R/frames" 4096 >> "$R/logs/render.log" 2>&1 || fail render_reference
say "DONE"
