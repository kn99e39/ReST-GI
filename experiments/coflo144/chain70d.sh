#!/bin/bash
# WL144 development chain 3 on vislab70, host GPU 0: the resolution check alone on the card, then the Global training of
# dev_a.json (lr 3e-4, clip 1) and dev_b.json (lr 1e-3, clip 1) side by side on the records of dev.json.
#   setsid nohup bash chain70d.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
R=$W/results/coflo144
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_d.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-D pid $$"
step d_resolution_smoke timeout -k 20 900 $PY -u $E/resolution_check.py $E/dev.json $R/dev/paths_s1.npz --sizes .8 --launches 2 &&
  step d_resolution timeout -k 20 5400 $PY -u $E/resolution_check.py $E/dev.json $R/dev/paths_s1.npz $R/dev/paths_s2.npz
for v in a b; do
  mkdir -p "$R/dev_$v"
  for f in records medium_kernel.pt glass_boundary.pt; do ln -sfn "$R/dev/$f" "$R/dev_$v/$f"; done
done
step d_train_a timeout -k 20 14400 $PY -u $E/lego_run.py train $E/dev_a.json &
step d_train_b timeout -k 20 14400 $PY -u $E/lego_run.py train $E/dev_b.json &
wait
for v in a b; do step d_train_$v timeout -k 20 14400 $PY -u $E/lego_run.py train $E/dev_$v.json || true; done   # after an error: alone, resumed
say "DONE-D"
