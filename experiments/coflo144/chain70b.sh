#!/bin/bash
# WL144 development chain 2 on vislab70, host GPU 0: waits for chain70.sh, then the tests, one training record and the
# first 3,000 training steps on it, one physical state, the medium kernel with more walks, all records, the Global training and one learned state.
#   setsid nohup bash chain70b.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
C=experiments/coflo144/dev.json
OUT=$W/results/coflo144/dev
say(){ echo "$(date '+%F %T') $*" >> "$W/chain.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
RUN="$PY -u experiments/coflo144/lego_run.py"
say "CHAIN-B pid $$"
step b_state_diag timeout 1800 $PY -u experiments/coflo144/state_diag.py $C || true
step b_test_boundary_training timeout 1800 $PY -m unittest tests.test_coflo_boundary_training || true
step b_record0 $RUN records $C --count 1 && step b_probe3000 $RUN train $C --probe 3000 || true
step b_state_physical_h0 $RUN state $C --half 0 --arm physical || true
step b_test_mesh_domain timeout 1800 $PY -m unittest tests.test_coflo_mesh_domain || true
[ -f "$OUT/medium_kernel_8m.pt" ] || cp "$OUT/medium_kernel.pt" "$OUT/medium_kernel_8m.pt"
[ -f "$OUT/learned_h0.npz" ] && [ ! -f "$OUT/learned_h0_8m.npz" ] && cp "$OUT/learned_h0.npz" "$OUT/learned_h0_8m.npz"
step b_kernel $RUN kernel $C || true
step b_response $PY -u experiments/coflo144/response_check.py $C --packets 1048576 || true
# Dr.Jit 0.4.6 can lock up in its allocator after the card ran out of memory: time limit and retries (finished records stay)
for i in 1 2 3; do step b_records timeout -k 20 2700 $RUN records $C && break; done
[ -f "$W/logs/b_records.ok" ] && for i in 1 2 3; do step b_train timeout -k 20 9000 $RUN train $C && break; done
step b_state_learned_h0 $RUN state $C --half 0 --arm learned || true
say "DONE-B"
