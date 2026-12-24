#!/bin/bash
# WL144 diagnostic on vislab70, host GPU 0, after chain70d.sh: near_surface_check.py alone on the card (smoke, then full).
#   setsid nohup bash chain70e.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
D=$W/results/coflo144/dev
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_e.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-E pid $$"
step e_near_smoke timeout -k 20 900 $PY -u $E/near_surface_check.py $E/dev.json $D/paths_s1.npz --sizes .2 .1 --launches 2 --spp 4 &&
  step e_near timeout -k 20 5400 $PY -u $E/near_surface_check.py $E/dev.json $D/paths_s1.npz $D/paths_s2.npz
say "DONE-E"
