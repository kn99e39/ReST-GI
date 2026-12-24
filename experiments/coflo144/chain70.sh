#!/bin/bash
# WL144 development chain on vislab70, host GPU 0 (RTX 3090): tests, learned parts, response check, references, one
# state of each arm, and the timing probe of the Global training. Runs detached; every step is skipped when its .ok exists.
#   setsid nohup bash chain70.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo" || exit 1
mkdir -p "$W/logs"
exec 9>"$W/chain.lock"; flock -n 9 || exit 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
C=experiments/coflo144/dev.json
OUT=$W/results/coflo144/dev
mkdir -p "$OUT"
say(){ echo "$(date '+%F %T') $*" >> "$W/chain.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
RUN="$PY -u experiments/coflo144/lego_run.py"
say "CHAIN pid $$"
for t in test_coflo_mesh_domain test_coflo_boundary_training test_coflo_transport_b2c_atoms test_coflo_transport_b2e test_coflo_transport_b2c test_coflo_optical_room; do
  step "$t" timeout 1800 $PY -m unittest tests.$t || true
done
step boundary $RUN boundary $C &
step kernel $RUN kernel $C &
for h in 0 1; do step ref_h$h $PY -u experiments/coflo144/reference.py $OUT/R0_h$h.npz --resolution 256 --spp 2048 --seed $((h + 11)); done &
wait
step response $PY -u experiments/coflo144/response_check.py $C --packets 1048576 || true
step train_probe $RUN train $C --probe 2 || true
step state_learned_h0 $RUN state $C --half 0 --arm learned || true
step state_physical_h0 $RUN state $C --half 0 --arm physical || true
say "DONE"
