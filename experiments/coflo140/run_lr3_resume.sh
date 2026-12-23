#!/bin/bash
# WL140, LabServer69: resumes the LR3 chain after the stand-still of its two oracle halves (worklog 5.5).
#   1. waits for the development checks that hold the card (scratch/split_dev) to end
#   2. development probe dev_lr3_alone.json: one oracle half alone, every stage of the protocol at 2 launches
#   3. when the probe ends and no stage of it held 21 GiB or more of device memory: the LR3 chain is started again on
#      its unchanged snapshot (finished steps are kept by their .ok markers) with NEED_MIB = CAP_MIB = 24000, so every
#      step of it holds the card alone and the two halves of an arm run one after the other
#   otherwise: REVIEW in the status file and nothing is started.
# Status: ~/rest_coflo140/scratch/lr3_resume/run.status
set -u
ROOT=$HOME/rest_coflo140
W=$ROOT/scratch/lr3_resume
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
ST=$W/run.status
DEV=$ROOT/scratch/split_dev
mkdir -p "$W"
echo "WAIT $(date +%T)" >> "$ST"
while pgrep -x -f "bash dev_hold.sh" > /dev/null; do sleep 20; done
free=0
while [ "$free" -lt 2 ]; do
  n=$(ls "$ROOT/gpu_slots" 2>/dev/null | wc -l)
  g=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$n" = 0 ] && [ "$g" = 0 ]; then free=$((free + 1)); else free=0; fi
  sleep 15
done
echo "PROBE $(date +%T)" >> "$ST"
# the probe runs on the development tree of the split checks (same package as the snapshots, plus the probe's config)
cd "$DEV/tree" || { echo "REVIEW no tree" >> "$ST"; exit 1; }
export PYTHONUTF8=1
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 2; done ) > "$W/gpu.log" 2>&1 &
MON=$!
timeout 5400 "$PY" -u -B experiments/coflo140/scene_run.py state experiments/coflo140/dev_lr3_alone.json --arm oracle --half 0 > "$W/probe.log" 2>&1
rc=$?
kill $MON 2> /dev/null
REC=$DEV/tree/results/coflo140/dev/lr3_alone/lr3_oracle_h0.json
if [ $rc -ne 0 ] || [ ! -f "$REC" ]; then
  echo "REVIEW probe ended with code $rc $(date +%T)" >> "$ST"; exit 1
fi
PEAK=$("$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(max(v for v in r['peak_process_gpu_gb'].values() if v is not None))" "$REC")
echo "PROBE_OK $(date +%T) peak process device memory $PEAK GiB" >> "$ST"
if ! "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) < 21.0 else 1)" "$PEAK"; then
  echo "REVIEW peak of one process alone is 21 GiB or more $(date +%T)" >> "$ST"; exit 1
fi
cd "$ROOT/scene_lr3" || exit 1
echo "RESUME $(date -Is) halves one after the other (NEED_MIB = CAP_MIB = 24000): one oracle half alone held $PEAK GiB at its peak in the development probe dev_lr3_alone (2 launches)" >> run.status
( NEED_MIB=24000 CAP_MIB=24000 setsid nohup bash chain.sh lr3 experiments/coflo140/protocol_lr3.json >> chain.out 2>&1 < /dev/null & )
echo "RELAUNCHED $(date +%T)" >> "$ST"
