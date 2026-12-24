#!/bin/bash
# WL144 development on vislab70, host GPU 0 (repo_layout): the Lego scene on the atlas with separate faces and the state layout.
# The finest patch size whose physical state fits the card is used for the rest: medium kernel, records, training, learned state.
# Dr.Jit 0.4.6 can lock up after the card ran out of memory, so every step has a time limit; a smaller state follows a failure.
#   setsid nohup bash chain70i.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_layout" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
RUN="$PY -u $E/lego_run.py"
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_i.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-I pid $$"
T=
for s in e2 e3 e4; do
  if step "i_${s}_physical_h0" timeout -k 20 9000 $RUN state $E/dev_$s.json --half 0 --arm physical; then T=$s; break; fi
done
[ -n "$T" ] || { say "DONE-I no patch size fits"; exit 1; }
C=$E/dev_$T.json; O=$W/results/coflo144/dev_$T
# the learned glass boundary depends on the material alone
cp -n "$W/results/coflo144/dev/glass_boundary.pt" "$W/results/coflo144/dev/glass_boundary.json" "$O/"
step "i_${T}_kernel" timeout -k 20 9000 $RUN kernel $C
for i in 1 2 3; do step "i_${T}_records" timeout -k 20 9000 $RUN records $C && break; done
[ -f "$W/logs/i_${T}_records.ok" ] && for i in 1 2 3; do step "i_${T}_train" timeout -k 20 43200 $RUN train $C && break; done
[ -f "$W/logs/i_${T}_kernel.ok" ] && step "i_${T}_learned_h0" timeout -k 20 14400 $RUN state $C --half 0 --arm learned
say "DONE-I $T"
