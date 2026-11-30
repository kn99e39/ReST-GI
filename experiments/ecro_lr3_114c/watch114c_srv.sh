#!/usr/bin/env bash
# WL114C local watcher after Amendment 1 (no local GPU use): waits for SRV_EVAL_DONE on LabServer69, fetches the runs (no resume
# files), the server evaluation renders and dark.json, then runs analyze114c (CPU) and fig114c (CPU). No manual gate.
set -u
cd /c/Projects/ReST-GI/experiments/ecro_lr3_114c
R=../../results/ecro_lr3_114c; A=../../results/ecro_lr3_114a/primary
TPY=/c/Projects/TransGI_Reproduction/.venv/Scripts/python.exe
ST=$R/watch_srv.status; LOG=$R/watch_srv.log
log() { echo "$* $(date -Iseconds)" >> $LOG; }
log "watch_srv start"
until ssh -o ConnectTimeout=30 LabServer69 'grep -q SRV_EVAL_DONE ~/rest_wl114c/results/logs/srv_eval.log' 2>/dev/null; do
  echo "WAIT server eval $(date -Iseconds)" > $ST; sleep 300
done
mkdir -p $R/server $R/eval
ssh LabServer69 'cd ~/rest_wl114c/results && tar -cf - --exclude=resume.pt --exclude=resume.pt.tmp $(ls -d VDEN VLR gate_*.json logs tests 2>/dev/null)' | tar -xf - -C $R/server || { log "FAILED fetch runs"; exit 1; }
ssh LabServer69 'cd ~/rest_wl114c/results/eval && tar -cf - .' | tar -xf - -C $R/eval || { log "FAILED fetch eval"; exit 1; }
scp -q LabServer69:rest_wl114c/results/dark.json $R/dark.json || { log "FAILED fetch dark"; exit 1; }
log "fetched"
echo "RUN analyze $(date -Iseconds)" > $ST
CUDA_VISIBLE_DEVICES= $TPY -B analyze114c.py $R $A > $R/log_analyze.log 2>&1 || { log "FAILED analyze"; echo "FAILED analyze" > $ST; exit 1; }
CUDA_VISIBLE_DEVICES= $TPY -B fig114c.py $R ../../evaluation/114C > $R/log_figures.log 2>&1 || log "figures failed (non-fatal)"
echo "DONE $(date -Iseconds)" > $ST
log "WATCH114C_SRV_DONE"
