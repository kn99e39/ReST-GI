#!/bin/bash
# WL144 diagnostic on vislab70, host GPU 0, merged package (repo_atlas): near_surface_check.py over atlas settings.
# The carriers are built first, one process per arm (atlas construction is single-threaded CPU work), then the check runs alone.
#   setsid nohup bash chain70g.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_atlas" || exit 1
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
E=experiments/coflo144
D=$W/results/coflo144/dev
ARMS=(grid:.2 atlas:.2 atlas:.2:.02 atlas:.3:.02 atlas:.4:.02 atlas:.1:.02)
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_g.status"; }
step(){ local n=$1; shift; [ -f "$W/logs/$n.ok" ] && return 0; local t=$SECONDS; say "START $n"
  if "$@" >"$W/logs/$n.log" 2>&1 </dev/null; then touch "$W/logs/$n.ok"; say "OK $n $((SECONDS - t)) s"; else say "FAIL $n exit $? after $((SECONDS - t)) s"; return 1; fi; }
say "CHAIN-G pid $$"
step g_near_smoke timeout -k 20 900 $PY -u $E/near_surface_check.py $E/dev.json $D/paths_s1.npz --arms grid:.2 grid:.4 --launches 2 --spp 4 || { say "DONE-G"; exit 1; }
pids=(); good=()
for a in "${ARMS[@]:1}"; do step "g_build_${a//:/_}" timeout -k 20 10800 $PY -u $E/near_surface_check.py $E/dev.json $D/paths_s1.npz --arms $a --build-only & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
for a in "${ARMS[@]}"; do { [ "$a" = grid:.2 ] || [ -f "$W/logs/g_build_${a//:/_}.ok" ]; } && good+=("$a"); done
step g_near timeout -k 20 5400 $PY -u $E/near_surface_check.py $E/dev.json $D/paths_s1.npz $D/paths_s2.npz --arms "${good[@]}"
say "DONE-G"
