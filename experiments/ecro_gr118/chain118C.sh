#!/bin/bash
# WL118 Stage B / C development chain on LabServer69 (ONE detached process; resumable via .done markers). Development workloads only.
#   Phase T (uncontended, sequential): bucket-cost probe of arm A (phi* input) on V_SSS_ANIM at scales 1 / 1.5 / 2 / 3
#   Phase Q (3 concurrent processes; 6 ran out of GPU memory, see status): arm A quality on every development workload for the frozen tau grid (tau* input)
set -u
W=$HOME/rest_wl118
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
export RT117_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_VERSION=3.8.0
export LD_LIBRARY_PATH=$HOME/rest_dyn101/external/mi39_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
E=$W/repo/experiments/ecro_gr118
O=$W/repo/results/ecro_gr118/stageC_dev
mkdir -p $O/logs $O/bucket $O/simA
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
    echo "$(date '+%F %T') waiting util=$U procs=$P" >> $O/wait.log; sleep 5
  done
}
say "CHAIN118C START commit=$(cat $W/repo/DEPLOYED_COMMIT)"
for sc in 1 1.5 2 3; do
  n=bucket_anim_scale$sc
  [ -f $O/logs/$n.done ] && continue
  idle; say "start $n"
  ( cd $E && timeout 3600 $PY -B rt118.py V_SSS_ANIM A $O/bucket/rt_V_SSS_ANIM_A_scale$sc --scale=$sc --tau=0.003 --bucketcost=1 ) > $O/logs/$n.log 2>&1 \
    && { touch $O/logs/$n.done; say "done $n"; } || say "FAILED $n"
done
say "PHASE T END"
JOBS=$O/jobs.txt; : > $JOBS
for tau in 0.0005 0.001 0.002 0.003 0.005 0.01; do
  echo "simA_s86_SEL_$tau s86 SEL $tau $O/simA/s86_SEL_$tau.json --frames=1" >> $JOBS
  echo "simA_s86_ANIM_$tau s86 V_SSS_ANIM $tau $O/simA/s86_V_SSS_ANIM_$tau.json --frames=1" >> $JOBS
  echo "simA_s86_ANIM3_$tau s86 V_SSS_ANIM $tau $O/simA/s86_V_SSS_ANIM_scale3_$tau.json --scale=3" >> $JOBS
  for seq in SEQ_A_lift SEQ_B_slide SEQ_C_independent; do for arm in OB1 B1 CAR1; do
    echo "simA_sss_${seq}_${arm}_$tau sss $seq $arm $tau $O/simA/sss_${seq}_${arm}_$tau.json" >> $JOBS
  done; done
done
run_q() {
  local n=$1; shift
  [ -f $O/logs/$n.done ] && return 0
  ( cd $E && timeout 7200 $PY -B simA118.py "$@" ) > $O/logs/$n.log 2>&1 && { touch $O/logs/$n.done; echo "$(date '+%F %T') done $n" >> $ST; } \
    || echo "$(date '+%F %T') FAILED $n" >> $ST
}
export -f run_q; export O ST E PY
xargs -P 3 -L 1 bash -c 'run_q "$@"' _ < $JOBS
say "PHASE Q END"
say "CHAIN118C END"
