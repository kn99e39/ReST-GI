#!/usr/bin/env bash
# WL114C local watcher (detached via Start-Process; no manual gate): waits for the LabServer69 chain's CHAIN114C_DONE, fetches every
# run (no resume files), waits for the higher-precision probes, then Stage C renders (eval114c, Mitsuba 3.6.4 TransGI venv), Stage D
# table analysis (dark114c), analysis / verdicts (analyze114c) and figures (fig114c). Each step is skipped when its output exists.
set -u
cd /c/Projects/ReST-GI/experiments/ecro_lr3_114c
R=../../results/ecro_lr3_114c; A=../../results/ecro_lr3_114a/primary
TPY=/c/Projects/TransGI_Reproduction/.venv/Scripts/python.exe
XPY=/c/Users/dna10/rest_x99_venv/Scripts/python.exe
ST=$R/watch.status; LOG=$R/watch.log
log() { echo "$* $(date -Iseconds)" >> $LOG; }
log "watch start"
until ssh -o ConnectTimeout=30 LabServer69 'grep -q CHAIN114C_DONE ~/rest_wl114c/results/logs/chain.log' 2>/dev/null; do
  echo "WAIT server $(date -Iseconds)" > $ST; sleep 300
done
log "server chain done"
mkdir -p $R/server
ssh LabServer69 'cd ~/rest_wl114c/results && tar -cf - --exclude=resume.pt --exclude=resume.pt.tmp $(ls -d VDEN VLR gate_*.json logs tests 2>/dev/null)' | tar -xf - -C $R/server || { log "FAILED fetch"; echo "FAILED fetch" > $ST; exit 1; }
log "fetched"
until grep -q HP_DONE $R/hp/hp.log 2>/dev/null; do echo "WAIT hp $(date -Iseconds)" > $ST; sleep 60; done
specs=("HIST_B=$A/model_B"); dspecs=("HIST_B=$A/model_B:F")
for rec in VDEN VLR; do for s in 10202 10203 10208; do for d in D6 F; do
  m=$R/server/$rec/${d}_$s
  if [ -f $m/model.pt ]; then specs+=("${rec}_${d}_$s=$m"); dspecs+=("${rec}_${d}_$s=$m:$d"); fi
done; done; done
echo "RUN eval $(date -Iseconds)" > $ST
$TPY -B eval114c.py $A/data $R/eval "${specs[@]}" > $R/log_eval.log 2>&1 || { log "FAILED eval"; echo "FAILED eval" > $ST; exit 1; }
log "eval done"
echo "RUN dark $(date -Iseconds)" > $ST
$XPY -B dark114c.py $A/data $R/prep/aux114c.npz $R/hp $R/dark.json "${dspecs[@]}" > $R/log_dark.log 2>&1 || { log "FAILED dark"; echo "FAILED dark" > $ST; exit 1; }
log "dark done"
echo "RUN analyze $(date -Iseconds)" > $ST
$TPY -B analyze114c.py $R $A > $R/log_analyze.log 2>&1 || { log "FAILED analyze"; echo "FAILED analyze" > $ST; exit 1; }
log "analyze done"
$TPY -B fig114c.py $R ../../evaluation/114C > $R/log_figures.log 2>&1 || log "figures failed (non-fatal)"
echo "DONE $(date -Iseconds)" > $ST
log "WATCH114C_DONE"
