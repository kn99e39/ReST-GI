#!/bin/bash
# WL139B Stages B + C on LabServer69: sss:0 pose A, Phase D budget (32 launches x 4,194,304 packets, 64 spp per half),
# arms C0, B1, B2 (terminal), C1, C2 (complete); half 0 then half 1 (detached)
set -E
R=$HOME/rest_coflo139a/repo
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
O=$R/results/coflo139b/main
mkdir -p $O
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > $O/gpu.csv 2>&1 &
GPUPID=$!
trap 'kill $GPUPID 2>/dev/null' EXIT
echo "start $(date +%T)" > $O/chain.status
for h in 0 1; do
  echo "half $h $(date +%T)" >> $O/chain.status
  (cd $R/experiments/coflo139b && PYTHONUTF8=1 $PY compose139b.py $O halves=$h arms=C0,B,C1,C2 >> $O/run.log 2>&1) || { echo "fail half $h $(date +%T)" >> $O/chain.status; exit 1; }
done
echo "exit 0 $(date +%T)" >> $O/chain.status
