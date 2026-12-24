#!/bin/bash
# WL144 development on vislab70, host GPU 0 (repo_layout): the Lego scene of dev.json with the diffuse patches on the state layout.
#   setsid nohup bash chain70h.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_layout" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
D=$W/results/coflo144/dev
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_h.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-H pid $$"
mkdir -p "$W/results/coflo144/dev_l"
step h_layout_state timeout -k 20 5400 $PY -u $E/lego_run.py state $E/dev_l.json --half 0 --arm physical
say "DONE-H"
