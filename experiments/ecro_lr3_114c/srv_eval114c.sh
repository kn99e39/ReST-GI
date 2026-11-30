#!/usr/bin/env bash
# WL114C Amendment 1 (execution only): Stage C renders + Stage D table analysis on LabServer69 after the training chain is done.
# Re-renders the WL114A oracle tables and the historical WL114A B checkpoint on this machine (same seeds), then every WL114C
# checkpoint; dark114c on validation + probe items. Writes SRV_EVAL_DONE to results/logs/srv_eval.log. Resumable (both scripts skip
# finished items).
set -u
B=$HOME/rest_wl114c; C=$B/repo/experiments/ecro_lr3_114c; D=$HOME/rest_wl114b/data_lr3/data; R=$B/results; W=$B/wl114a
PY=$HOME/venvs/transgi/bin/python
export WL114C_XML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml PYTHONUNBUFFERED=1
log() { echo "$* $(date -u +%FT%TZ)" >> $R/logs/srv_eval.log; }
log "srv_eval start (waiting for CHAIN114C_DONE)"
until grep -q CHAIN114C_DONE $R/logs/chain.log; do sleep 120; done
log "chain done; evaluating"
cd $C
specs=("oracle_D6=table:$W/oracle_tables.npz:B_D6" "oracle_F=table:$W/oracle_tables.npz:B_F" "HIST_B=$W/model_B")
dspecs=("HIST_B=$W/model_B:F")
for rec in VDEN VLR; do for s in 10202 10203 10208; do for d in D6 F; do
  m=$R/$rec/${d}_$s
  if [ -f $m/model.pt ]; then specs+=("${rec}_${d}_$s=$m"); dspecs+=("${rec}_${d}_$s=$m:$d"); fi
done; done; done
free_ok() { [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 7000 ]; }   # other users' jobs share this GPU
run_step() {   # name cmd... : waits for >= 7 GB free VRAM, retries up to 6 times (both scripts resume)
  local name=$1; shift
  for a in 1 2 3 4 5 6; do
    until free_ok; do sleep 60; done
    "$@" >> $R/logs/srv_eval_$name.log 2>&1 && return 0
    log "$name attempt $a failed"; sleep 120
  done
  return 1
}
run_step render $PY -B eval114c.py $D $R/eval "${specs[@]}" || { log "FAILED render"; exit 1; }
log "render done"
run_step dark $PY -B dark114c.py $D $B/aux114c.npz $B/hp $R/dark.json "${dspecs[@]}" || { log "FAILED dark"; exit 1; }
log "SRV_EVAL_DONE"
