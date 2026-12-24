#!/bin/bash
# WL144 on vislab70, host GPU 0 (repo_land, the package merged for Canonical_CoFLO): waits for chain I, then measures the spread of
# repeated state builds.
#   setsid nohup bash chain70j.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_land" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
echo "$(date '+%F %T') CHAIN-J pid $$" >> "$W/chain_j.status"
timeout -k 20 3600 $PY -u experiments/coflo144/layout_repeat.py 4 > "$W/logs/j_layout_repeat.log" 2>&1 </dev/null
echo "$(date '+%F %T') DONE-J exit $?" >> "$W/chain_j.status"
