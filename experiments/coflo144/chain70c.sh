#!/bin/bash
# WL144 diagnostics on vislab70, host GPU 0. Path orders (3.6 GB) run beside the training of chain70b.sh, not
# beside its record build, which needs the whole card; the resolution check waits for the end of that chain.
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
C=experiments/coflo144/dev.json
OUT=$W/results/coflo144/dev
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_c.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-C pid $$"
until grep -q "START b_train\|DONE-B" "$W/chain.status" || ! pgrep -f "bash.*chain70b" >/dev/null; do sleep 30; done
step c_paths_s2 $PY -u experiments/coflo144/path_orders.py $C $OUT/paths_s2.npz --spp 256 --seed 2
step c_paths_mitsuba_offset $PY -u experiments/coflo144/path_orders.py $C $OUT/paths_off.npz --spp 256 --seed 3 --offset 1.27e-4
exec 9>"$W/chain.lock"; flock 9
step c_resolution $PY -u experiments/coflo144/resolution_check.py $C $OUT/paths_s1.npz $OUT/paths_s2.npz
say "DONE-C"
