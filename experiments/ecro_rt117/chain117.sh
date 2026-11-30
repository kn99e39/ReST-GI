#!/bin/bash
# WL117 evidence chain on LabServer69 (ONE detached setsid process; resumable: a step with its .done marker is skipped).
#   setsid -f bash ~/rest_rt117/repo/experiments/ecro_rt117/chain117.sh PHASE > ~/rest_rt117/out/chain_PHASE.log 2>&1
# PHASE: dev  = correctness + profiles + quick timings (development evidence; may run on a shared GPU, labelled)
#        prim = primary timings (every step waits for an uncontended GPU: no foreign compute process, utilisation < 5 % for 10 s)
# Never preempts other jobs; waits instead.
set -u
PH=${1:-dev}
W=$HOME/rest_rt117
E=$W/repo/experiments/ecro_rt117
O=$W/out/$PH
mkdir -p $O/logs
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python          # torch 2.3.1+cu121 (+ Mitsuba 3.5.1 in site-packages)
PYTG=$HOME/venvs/transgi/bin/python                                  # Mitsuba 3.6.4 / Dr.Jit 1.0.5 / torch 2.6 (WL114C eval stack)
export RT117_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0 DYN101_MI_VERSION=3.8.0
export LD_LIBRARY_PATH=$HOME/rest_dyn101/external/mi39_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export WL117_LR3_XML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
export WL117_LR3_DATA=$W/results/ecro_lr3_114a/primary/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/chain.log; }
idle() {   # uncontended gate (prim) / free-memory gate (dev)
  while true; do
    U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    P=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$PH" = prim ]; then
      ok=1; for i in 1 2 3 4 5; do U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1); P=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$U" -lt 5 ] && [ "$P" -eq 0 ] || ok=0; sleep 2; done
      [ $ok = 1 ] && return 0
    else
      [ "$F" -gt 12000 ] && return 0
    fi
    echo "$(date -u +%FT%TZ) waiting GPU util=$U procs=$P free=$F" >> $O/wait.log; sleep 60
  done
}
step() {   # step NAME CMD...
  local n=$1; shift
  [ -f $O/logs/$n.done ] && { log "skip $n"; return 0; }
  idle; log "start $n"
  ( cd $E && "$@" ) > $O/logs/$n.log 2>&1
  local rc=$?
  if [ $rc = 0 ]; then touch $O/logs/$n.done; log "done $n"; else log "FAILED $n rc=$rc"; fi
  return 0
}
log "chain $PH start commit $(cat $W/repo/DEPLOYED_COMMIT)"
nvidia-smi > $O/nvidia_smi_start.txt
Q=""; [ "$PH" = dev ] && Q="--quick"
NC=""; [ "$PH" = dev ] && NC="--no-contention-check"
if [ "$PH" = dev ]; then
  step t_lr3      $PY -u test117_lr3.py $O/test117_lr3_F10202.json --spp-hq 512
  step t_lr3_s03  $PY -u test117_lr3.py $O/test117_lr3_F10203.json --ckpt $W/results/ecro_lr3_114c/server/VDEN/F_10203/model.pt --tag VDEN_F_10203 --spp-hq 0
  step t_lr3_s08  $PY -u test117_lr3.py $O/test117_lr3_F10208.json --ckpt $W/results/ecro_lr3_114c/server/VDEN/F_10208/model.pt --tag VDEN_F_10208 --spp-hq 0
  step prof_lr3   $PY -u prof117_lr3.py $O/prof117_lr3.json
  step rep_new    env RT117_REP_STACK=new $PY -u bench117_rep.py $O/rep_new.json --quick --no-contention-check
  step b117_tour  $PY -u run_b117.py V_SSS_TOUR B3_full $O/scene86/V_SSS_TOUR_B3_full --profile=1
  step t_compile  $PY -u test117_compile.py $O/test117_compile.json
fi
for M in B2 B3 B3_nocompile B3_nograph B3_nosplit B3_sparse B3_chunk B1; do
  step lr3_$M $PY -u bench117_lr3.py $M $O/lr3/$M.json $Q $NC
done
step lr3_B3_eager env RT117_FREEZE=0 $PY -u bench117_lr3.py B3_nograph $O/lr3/B3_nograph_eager.json $Q $NC
step lr3_B1_orig  env RT117_MI_SYSTEM=1 $PYTG -u bench117_lr3.py B1 $O/lr3/B1_orig364.json $Q $NC
if [ "$PH" = prim ]; then
  for WL in V_SSS_TOUR SEL V_NEAR_TOUR V_SSS_ANIM; do
    step a101_${WL}_Bsel  bash -c "cd ../ecro_dyn101 && $PY -u run_b101.py $WL B_sel $O/scene86/${WL}_B_sel_r1"
    step a101_${WL}_Bfull bash -c "cd ../ecro_dyn101 && $PY -u run_b101.py $WL B_full $O/scene86/${WL}_B_full"
    step b117_${WL}_full  $PY -u run_b117.py $WL B3_full $O/scene86/${WL}_B3_full
    step b117_${WL}_sel   $PY -u run_b117.py $WL B3_sel $O/scene86/${WL}_B3_sel
  done
  step b117_tour_nograph $PY -u run_b117.py V_SSS_TOUR B3_full_nograph $O/scene86/V_SSS_TOUR_B3_full_nograph
  step b117_tour_nocompile $PY -u run_b117.py V_SSS_TOUR B3_full_nocompile $O/scene86/V_SSS_TOUR_B3_full_nocompile
  step a101_tour_Asel bash -c "cd ../ecro_dyn101 && env -u DYN101_MI_DIR $PY -u run_a101.py V_SSS_TOUR A_sel $O/scene86/V_SSS_TOUR_A_sel_r1"
  for S in 1.5 2.0 3.0; do
    step scale_${S}_Bfull bash -c "cd ../ecro_dyn101 && $PY -u run_b101.py V_SSS_TOUR B_full $O/scale/s${S}_B_full --scale=$S"
    step scale_${S}_B3    $PY -u run_b117.py V_SSS_TOUR B3_full $O/scale/s${S}_B3_full --scale=$S --profile=1
  done
  step rep_new  env RT117_REP_STACK=new $PY -u bench117_rep.py $O/rep_new.json
  step rep_orig env -u RT117_MI_DIR -u DYN101_MI_DIR RT117_REP_STACK=orig $PY -u bench117_rep.py $O/rep_orig.json --arms OB1,B1,CAR1
fi
nvidia-smi > $O/nvidia_smi_end.txt
log "CHAIN117_${PH}_DONE"
