#!/bin/bash
# WL119A (D01) full-budget timing probes (development, not evidence): the costliest job types at the frozen budgets on the SPR layout and
# the ECRO layout, four concurrent processes as in the chain. Optionally waits for another root's ALLDONE / FAILED first, so that the
# probes run on an otherwise idle GPU (one detached server chain).
#   bash probe_d01.sh PROBEROOT [WAITFOR_ROOT]
set -E -o pipefail
P=$1; W=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$P/C"; LOG=$P/probe.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trap 'log "FAILED at line $LINENO"; touch "$P/FAILED"; kill $GM 2>/dev/null; exit 1' ERR
if [ -n "$W" ]; then while [ ! -e "$W/ALLDONE" ] && [ ! -e "$W/FAILED" ]; do sleep 20; done; fi
log "START $(hostname)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > "$P/gpu.csv" 2>&1 &
GM=$!
echo '{"decisions": {"layout": "spr"}}' > "$P/C/stageC1.json"
$PY plan_d01.py "$P" C2data 1 >> "$LOG" 2>&1
$PY plan_d01.py "$P" Ddata 1 >> "$LOG" 2>&1
read -r DIEL OPQ <<< "$($PY -c "
import json; c=json.load(open('$P/cfg_D_train.json'))
d=[i for i,x in enumerate(c) if x['object']['kind']=='diel'][:4]; o=[i for i,x in enumerate(c) if x['object']['kind']=='opaque'][:4]
print(','.join(map(str,d)), ','.join(map(str,o)))")"
grp() {   # grp NAME JOB... : the job lines run concurrently; wall time and per-job time are logged
  local name=$1; shift; local s; s=$(date +%s.%N); local pids=()
  for j in "$@"; do
    ( t0=$(date +%s.%N); $PY -u $j >> "$P/out_$name.txt" 2>&1; echo "$name job $(python3 -c "print(round($(date +%s.%N)-$t0,1))")s $j" >> "$LOG" ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  log "$name n=$# wall=$(python3 -c "print(round($(date +%s.%N)-$s,1))")s"
}
grp C1_table_S_spr_x1 "stageC_d01.py $P table S_spr 1 0 65536 16384"
grp C2s_S_x4 "stageC_d01.py $P lighttab C2s_S cfg_C2s_S.json 0 0 16384 4096" "stageC_d01.py $P lighttab C2s_S cfg_C2s_S.json 0 1 16384 4096" \
             "stageC_d01.py $P lighttab C2s_S cfg_C2s_S.json 1 0 16384 4096" "stageC_d01.py $P lighttab C2s_S cfg_C2s_S.json 1 1 16384 4096"
grp C2_S_x4 "stageC_d01.py $P lighttab C2_S cfg_C2_S.json 0 0 16384 4096" "stageC_d01.py $P lighttab C2_S cfg_C2_S.json 0 1 16384 4096" \
            "stageC_d01.py $P lighttab C2_S cfg_C2_S.json 1 0 16384 4096" "stageC_d01.py $P lighttab C2_S cfg_C2_S.json 1 1 16384 4096"
grp C2s_O_x4 "stageC_d01.py $P lighttab C2s_O cfg_C2s_O.json 0 0 16384 4096" "stageC_d01.py $P lighttab C2s_O cfg_C2s_O.json 0 1 16384 4096" \
             "stageC_d01.py $P lighttab C2s_O cfg_C2s_O.json 1 0 16384 4096" "stageC_d01.py $P lighttab C2s_O cfg_C2s_O.json 1 1 16384 4096"
J=(); for i in ${DIEL//,/ }; do J+=("stageC_d01.py $P lighttab D_train cfg_D_train.json $i 0 4096 1024"); done
grp D_train_diel_spr_x4 "${J[@]}"
J=(); for i in ${OPQ//,/ }; do J+=("stageC_d01.py $P lighttab D_train cfg_D_train.json $i 0 4096 1024"); done
grp D_train_opaque_spr_x4 "${J[@]}"
log DONE
kill $GM 2>/dev/null
touch "$P/ALLDONE"
