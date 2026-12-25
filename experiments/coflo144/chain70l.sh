#!/bin/bash
# WL144 development on vislab70, host GPU 0 (repo_layout with ExitRays.bound and FunctionalField.compact in place): the learned state of
# dev_e2, half 0, that ran out of memory in chains I and K. Waits for chain K (half 1 of both arms).
#   setsid nohup bash chain70l.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_layout" || exit 1
while pgrep -f "bash experiments/coflo144/chain70k.sh" >/dev/null; do sleep 10; done
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_l.status"; }
run(){ say "START $1"; if timeout -k 20 14400 $PY -u $E/lego_run.py state $E/dev_e2.json --half $3 --arm $2 > "$W/logs/$1.log" 2>&1 </dev/null; then say "OK $1"; else say "FAIL $1 exit $?"; fi; }
say "CHAIN-L pid $$"
run l_learned_h0 learned 0
say DONE-L
