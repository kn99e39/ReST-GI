#!/bin/bash
# WL118 Stage A chain on LabServer69 (ONE detached setsid process; resumable: a step with its .done marker is skipped).
#   setsid nohup bash ~/rest_wl118/repo/experiments/ecro_gr118/chain118A.sh > ~/rest_wl118/out/chainA.log 2>&1 < /dev/null & disown
# Phase T: timing / cost attribution, strictly sequential, each step waits for an uncontended GPU (no foreign compute process and
#          utilisation < 5 % for 10 s). F = the WL117 optimised full recompute (run_b117.py B3_full, bench117_lr3.py B3), unchanged code.
# Phase D: dependency attribution (stageA118.py) on the DEVELOPMENT workloads only, 4 concurrent processes (not timed).
set -u
W=$HOME/rest_wl118
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python          # torch 2.3.1+cu121
export RT117_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_VERSION=3.8.0
export LD_LIBRARY_PATH=$HOME/rest_dyn101/external/mi39_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export WL117_LR3_XML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
export WL117_LR3_DATA=$W/repo/results/ecro_lr3_114a/primary/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
E117=$W/repo/experiments/ecro_rt117
E118=$W/repo/experiments/ecro_gr118
O=$W/repo/results/ecro_gr118/stageA
mkdir -p $O/logs $O/timing $O/cost $O/dep
ST=$O/status.txt
say() { echo "$(date '+%F %T') $*" >> $ST; }
idle() {
  while true; do
    ok=1
    for i in 1 2 3 4 5; do
      U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
      P=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
      { [ "$U" -lt 5 ] && [ "$P" -eq 0 ]; } || ok=0; sleep 2
    done
    [ $ok = 1 ] && return 0
    echo "$(date '+%F %T') waiting util=$U procs=$P" >> $O/wait.log; sleep 5     # re-check quickly (a teardown sample must not idle the GPU)
  done
}
tstep() {   # tstep NAME DIR CMD...   (timed, uncontended)
  local n=$1 d=$2; shift 2
  [ -f $O/logs/$n.done ] && return 0
  idle; say "start $n load=$(cut -d' ' -f1 /proc/loadavg)"
  ( cd $d && timeout 5400 "$@" ) > $O/logs/$n.log 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch $O/logs/$n.done; say "done $n"; else say "FAILED $n rc=$rc (continuing)"; fi
}
say "CHAIN118A START commit=$(cat $W/repo/DEPLOYED_COMMIT) host=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> $ST
# ---------------- Phase T
for wl in V_SSS_TOUR V_NEAR_TOUR V_SSS_ANIM; do
  tstep F_s86_${wl} $E117 $PY -B run_b117.py $wl B3_full $O/timing/F_s86_${wl} --profile=1
done
for sc in 1.5 2 3; do
  tstep F_s86_V_SSS_TOUR_scale$sc $E117 $PY -B run_b117.py V_SSS_TOUR B3_full $O/timing/F_s86_V_SSS_TOUR_scale$sc --scale=$sc --profile=1
done
tstep F_lr3_B3 $E117 $PY -B bench117_lr3.py B3 $O/timing/F_lr3_B3.json
tstep cost_lr3 $E118 $PY -B cost118.py lr3 $O/cost/cost_lr3.json
for sc in 1 1.5 2 3; do
  tstep cost_s86_scale$sc $E118 $PY -B cost118.py s86 $O/cost/cost_s86_scale$sc.json --scale=$sc
done
say "PHASE T END"
# ---------------- Phase D (4 concurrent processes)
JOBS=$O/dep_jobs.txt; : > $JOBS
# development workloads only (protocol wl118.json: V_SSS_TOUR, V_NEAR_TOUR, SEQ_D, SEQ_E are held out for Stage D)
for wl in SEL V_SSS_ANIM; do echo "s86_${wl} s86 $wl $O/dep/s86_${wl}.json --frames=1" >> $JOBS; done
echo "s86_V_SSS_ANIM_scale3 s86 V_SSS_ANIM $O/dep/s86_V_SSS_ANIM_scale3.json --scale=3" >> $JOBS
for seq in SEQ_A_lift SEQ_B_slide SEQ_C_independent; do
  for arm in OB1 B1 CAR1; do echo "sss_${seq}_${arm} sss $seq $arm $O/dep/sss_${seq}_${arm}.json" >> $JOBS; done
done
run_dep() {
  local n=$1; shift
  [ -f $O/logs/$n.done ] && return 0
  echo "$(date '+%F %T') start $n" >> $ST
  ( cd $E118 && timeout 7200 $PY -B stageA118.py "$@" ) > $O/logs/$n.log 2>&1 && { touch $O/logs/$n.done; echo "$(date '+%F %T') done $n" >> $ST; } \
    || echo "$(date '+%F %T') FAILED $n (continuing)" >> $ST
}
export -f run_dep; export O ST E118 PY
xargs -P 4 -L 1 bash -c 'run_dep "$@"' _ < $JOBS
say "PHASE D END"
say "CHAIN118A END"
