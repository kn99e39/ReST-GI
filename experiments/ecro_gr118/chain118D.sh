#!/bin/bash
# WL118 Stage D chain on LabServer69 (ONE detached process; resumable via .done markers). Independent workloads only.
#   tau* / phi* are read from protocol/wl118_frozen.json (committed before this chain runs); arm A is skipped if tau* is null.
#   Phase T (uncontended, sequential): end-to-end timing of F / E1 / E2 / A / S (rt118.py) on V_SSS_TOUR / V_NEAR_TOUR (scale 1, paired
#            frames) and V_SSS_TOUR at scales 1.5 / 2 / 3; SSS generator-level F vs A (simA118 sss, eager, paired per event).
#   Phase Q (4 concurrent processes): arm A quality on the independent scene86 workloads (simA118) and the reference comparison
#            (refcmp118, 4,096-spp HQ renders vs the WL101 D6 references).
set -u
W=$HOME/rest_wl118
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
export RT117_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_VERSION=3.8.0
export LD_LIBRARY_PATH=$HOME/rest_dyn101/external/mi39_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
E=$W/repo/experiments/ecro_gr118
O=$W/repo/results/ecro_gr118/stageD
mkdir -p $O/logs $O/rt $O/simA $O/ref
ST=$O/status.txt
say() { echo "$(date '+%F %T') $*" >> $ST; }
FZ=$E/protocol/wl118_frozen.json
TAU=$($PY -c "import json;v=json.load(open('$FZ'))['tau_star'];print('' if v is None else v)")
phi_for() { $PY -c "import json,sys;d=json.load(open('$FZ'))['phi_star_by_scale'];print(d['$1'])"; }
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
tstep() {   # tstep NAME CMD...
  local n=$1; shift
  [ -f $O/logs/$n.done ] && return 0
  idle; say "start $n"
  ( cd $E && timeout 5400 "$@" ) > $O/logs/$n.log 2>&1 && { touch $O/logs/$n.done; say "done $n"; } || say "FAILED $n"
}
say "CHAIN118D START commit=$(cat $W/repo/DEPLOYED_COMMIT) tau*=${TAU:-none}"
mkdir -p $O/cost
tstep cost_sss $PY -B cost118.py sss $O/cost/cost_sss_refined.json     # refined-path attribution (dense 4x4, CAR-16): Q10
ARMS="F E1 E2 S"; [ -n "$TAU" ] && ARMS="F E1 E2 A S"
for wl in V_SSS_TOUR V_NEAR_TOUR; do
  PHI=$(phi_for 1)
  for a in $ARMS; do tstep rt_${wl}_$a $PY -B rt118.py $wl $a $O/rt/rt_${wl}_$a --tau=${TAU:-0} --phi=$PHI --frames=1; done
done
for sc in 1.5 2 3; do
  PHI=$(phi_for $sc)
  for a in $ARMS; do tstep rt_V_SSS_TOUR_scale${sc}_$a $PY -B rt118.py V_SSS_TOUR $a $O/rt/rt_V_SSS_TOUR_scale${sc}_$a --scale=$sc --tau=${TAU:-0} --phi=$PHI; done
done
if [ -n "$TAU" ]; then
  PHI=$(phi_for 1)
  for seq in SEQ_D_independent SEQ_E_fresh; do for arm in OB1 B1 B2 CAR1 CAR2; do
    tstep simA_sss_${seq}_$arm $PY -B simA118.py sss $seq $arm $TAU $O/simA/sss_${seq}_${arm}.json --phi=$PHI
  done; done
fi
say "PHASE T END"
if [ -n "$TAU" ]; then
  JOBS=$O/jobs.txt; : > $JOBS
  echo "simA_s86_V_SSS_TOUR simA118.py s86 V_SSS_TOUR $TAU $O/simA/s86_V_SSS_TOUR.json --frames=1 --phi=$(phi_for 1)" >> $JOBS
  echo "simA_s86_V_NEAR_TOUR simA118.py s86 V_NEAR_TOUR $TAU $O/simA/s86_V_NEAR_TOUR.json --frames=1 --phi=$(phi_for 1)" >> $JOBS
  echo "simA_s86_V_SSS_TOUR_scale3 simA118.py s86 V_SSS_TOUR $TAU $O/simA/s86_V_SSS_TOUR_scale3.json --scale=3 --phi=$(phi_for 3)" >> $JOBS
  echo "ref_V_SSS_TOUR refcmp118.py V_SSS_TOUR $TAU $(phi_for 1) $O/ref" >> $JOBS
  echo "ref_V_NEAR_TOUR refcmp118.py V_NEAR_TOUR $TAU $(phi_for 1) $O/ref" >> $JOBS
  run_q() {
    local n=$1; shift
    [ -f $O/logs/$n.done ] && return 0
    ( cd $E && timeout 7200 $PY -B "$@" ) > $O/logs/$n.log 2>&1 && { touch $O/logs/$n.done; echo "$(date '+%F %T') done $n" >> $ST; } \
      || echo "$(date '+%F %T') FAILED $n" >> $ST
  }
  export -f run_q; export O ST E PY
  xargs -P 4 -L 1 bash -c 'run_q "$@"' _ < $JOBS
fi
say "PHASE Q END"
say "CHAIN118D END"
