#!/bin/bash
# WL144 development on vislab70, host GPU 0 (repo_layout with ExitRays.bound): waits for chain J, then the learned state of dev_e2 that ran
# out of memory in chain I, and the second halves of both arms.
#   setsid nohup bash chain70k.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_layout" || exit 1
while pgrep -f "bash chain70j.sh" >/dev/null; do sleep 10; done
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_k.status"; }
run(){ say "START $1"; if timeout -k 20 14400 $PY -u $E/lego_run.py state $E/dev_e2.json --half $3 --arm $2 > "$W/logs/$1.log" 2>&1 </dev/null; then say "OK $1"; else say "FAIL $1 exit $?"; fi; }
say "CHAIN-K pid $$"
run k_learned_h0 learned 0
run k_physical_h1 physical 1
run k_learned_h1 learned 1
say DONE-K
