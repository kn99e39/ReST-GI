#!/bin/bash
# WL114B server chain (LabServer69): 72 diagnostic runs in NP (default 4) concurrent processes (one data load each), then a summary; detached.
cd $HOME/rest_wl114b/repo/experiments/ecro_lr3_114b
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
D=$HOME/rest_wl114b/data_lr3/data; O=$HOME/rest_wl114b/results
mkdir -p $O/logs
export PYTHONUNBUFFERED=1
echo "chain114b start $(date -u +%FT%TZ)" > $O/logs/chain.log
runs=()
for v in V0 VEPS VLR VWU VDEN VZERO; do for d in D6 F; do for s in 10202 10203 10204 10205 10206 10207; do runs+=("$d:$s:$v:2000"); done; done; done
pids=()
NP=${NP:-4}
for k in $(seq 0 $((NP-1))); do
  mine=(); for i in "${!runs[@]}"; do if [ $((i % NP)) -eq $k ]; then mine+=("${runs[$i]}"); fi; done
  $PY -B diag114b.py $D $O "${mine[@]}" > $O/logs/proc_$k.log 2>&1 &
  pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
echo "runs done bad=$bad $(date -u +%FT%TZ)" >> $O/logs/chain.log
nvidia-smi --query-gpu=utilization.gpu --format=csv >> $O/logs/chain.log
echo "CHAIN114B_DONE $(date -u +%FT%TZ)" >> $O/logs/chain.log
