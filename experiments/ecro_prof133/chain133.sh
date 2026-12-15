#!/bin/bash
# WL133 measurement chain on the local RTX 5080 (Git Bash; ONE detached process, launched with
#   Start-Process -WindowStyle Hidden 'C:\Program Files\Git\bin\bash.exe' '<repo>/experiments/ecro_prof133/chain133.sh <PHASE>').
# PHASE: dev  = quick development runs (results/prof133/dev; not evidence)
#        prim = primary measurements (results/prof133/primary); every step waits for an uncontended GPU and an idle CPU.
# Resumable: a step with its .done marker is skipped. Never preempts other jobs; waits instead.
set -u
PH=${1:-dev}
STEPS=${2:-${STEPS:-}}   # optional regex of step names to run (dev)
REPO=C:/Projects/ReST-GI
P=$REPO/experiments/ecro_prof133
PYN=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe          # new stack (Mitsuba 3.9.1 via RT117_MI_DIR)
PYL=$REPO/external/8dna26/.venv-cu128/Scripts/python.exe       # legacy stack (Mitsuba 3.5.1)
NSYS="C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe"
MI=$REPO/external/mi39_dyn101
export RT117_MI_DIR=$MI DYN101_MI_DIR=$MI DYN101_MI_VERSION=3.9.1
export WL117_LR3_XML=C:/Users/dna10/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
export WL117_LR3_DATA=$REPO/results/ecro_lr3_114a/primary/data
export RESTGI_RECON_STORE='C:\Projects\restgi_artifacts\ecro_recon_xri\store'
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 D01_LOOP_RECORD=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
if [ "$PH" = prim ]; then O=$REPO/results/prof133/primary; Q=""; else O=$REPO/results/prof133/dev; Q="--quick"; fi
export PROF133_OUT=$O
mkdir -p $O/logs $O/native $O/h2 $O/opt $O/nsys $O/ncu
STATUS=$O/chain.status
log() { echo "$(date +%FT%T%z) $*" | tee -a $O/chain.log; }
nproc_c() { nvidia-smi | awk '/Processes:/{p=1;next} p{gsub(/\|/,""); if ($4 ~ /^[0-9]+$/ && $5=="C") n++} END{print n+0}'; }
cpuload() { $PYN -c "import psutil;print(psutil.cpu_percent(interval=3))" 2>/dev/null || echo 0; }
idle() {
  [ "$PH" = prim ] || return 0
  while true; do
    ok=1
    for i in 1 2 3 4 5; do
      U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1); Pc=$(nproc_c)
      { [ "$U" -lt 5 ] && [ "$Pc" -eq 0 ]; } || ok=0; sleep 2
    done
    C=$(cpuload); awk -v c="$C" -v m="${CPU_MAX_PCT:-15}" 'BEGIN{exit !(c+0 < m+0)}' || ok=0
    [ $ok = 1 ] && return 0
    echo "$(date +%FT%T%z) waiting GPU util=$U procs=$Pc cpu=$C" >> $O/wait.log; sleep 60
  done
}
step() {   # step NAME DIR CMD...
  local n=$1 d=$2; shift 2
  [ -f $O/logs/$n.done ] && { log "skip $n"; return 0; }
  if [ -n "${STEPS:-}" ] && ! echo "$n" | grep -qE "^(${STEPS})$"; then return 0; fi   # optional step filter (dev)
  echo "RUNNING $n $(date +%FT%T%z)" > $STATUS
  idle; log "start $n cpu=$(cpuload) gpu_mem_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
  ( cd $d && export PROF133_T_START=$(date +%s.%N) && timeout ${STEP_TIMEOUT:-7200} "$@" ) > $O/logs/$n.log 2>&1
  local rc=$?
  if [ $rc = 0 ]; then touch $O/logs/$n.done; log "done $n"; else log "FAILED $n rc=$rc"; fi
  return 0
}
log "chain $PH start head $(git -C $REPO rev-parse HEAD) dirty=$(git -C $REPO status --porcelain -- experiments/ecro_prof133 | wc -l)"
nvidia-smi > $O/nvidia_smi_start.txt
RT=$REPO/experiments/ecro_rt117
NC=""; [ "$PH" = dev ] && NC="--no-contention-check"
# ------------------------------------------------------------ W_N native LR3 (WL117 tools unchanged) + W_R XRI
step n_bench_B3   $RT $PYN -u bench117_lr3.py B3 $O/native/bench_B3.json $Q $NC
step n_bench_B1   $RT $PYN -u bench117_lr3.py B1 $O/native/bench_B1.json $Q $NC
for k in 1 2 3; do step n_cold_$k $P $PYN -u native133.py cold $O/native/cold_$k.json; done
step n_memory     $P $PYN -u native133.py memory $O/native/memory.json
step n_prof117    $RT $PYN -u prof117_lr3.py $O/native/prof117_lr3.json
step n_tour       $RT $PYN -u run_b117.py V_SSS_TOUR B3_full $O/native/scene86_V_SSS_TOUR_B3_full
step n_sel        $RT $PYN -u run_b117.py SEL B3_full $O/native/scene86_SEL_B3_full
step n_xri        $P $PYN -u native133.py xri $O/native/xri.json $Q
step n_nsys       $P "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o $O/nsys/native_lr3_b3 $PYN -u native133.py nsys $O/native/nsys_done.json
# ------------------------------------------------------------ W_F functional E2 (WL126D)
step f_base       $P $PYL -u h2_133.py base $O/h2/base.json $Q
step f_detail     $P $PYL -u h2_133.py detail $O/h2/detail.json $Q
step f_dynamic    $P $PYL -u h2_133.py dynamic $O/h2/dynamic.json $Q
for k in 1 2 3; do step f_cold_$k $P $PYL -u h2_133.py cold $O/h2/cold_$k.json; done
step f_nsys       $P "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o $O/nsys/h2_e2 $PYL -u h2_133.py nsys $O/h2/nsys_done.json
# ------------------------------------------------------------ W_O optical (WL130 / WL130A)
step o_base       $P $PYL -u opt133.py base $O/opt/base.json $Q
step o_detail     $P $PYL -u opt133.py detail $O/opt/detail.json $Q
step o_dynamic    $P $PYL -u opt133.py dynamic $O/opt/dynamic.json $Q
for k in 1 2 3; do step o_cold_$k $P $PYL -u opt133.py cold $O/opt/cold_$k.json; done
step o_nsys       $P "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o $O/nsys/opt_sph $PYL -u opt133.py nsys $O/opt/nsys_done.json
# ------------------------------------------------------------ Nsight Systems summaries (CPU only)
for f in native_lr3_b3 h2_e2 opt_sph; do
  if [ -f $O/nsys/$f.nsys-rep ] && [ ! -f $O/logs/stats_$f.done ]; then
    "$NSYS" stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,nvtx_sum --format csv --force-export=true --force-overwrite=true -o $O/nsys/$f $O/nsys/$f.nsys-rep > $O/logs/stats_$f.log 2>&1 && touch $O/logs/stats_$f.done
    "$NSYS" export --type sqlite --force-overwrite=true -o $O/nsys/$f.sqlite $O/nsys/$f.nsys-rep >> $O/logs/stats_$f.log 2>&1
  fi
done
# ------------------------------------------------------------ Nsight Compute (only if counters are permitted; see ncu_probe)
if [ -f $P/ncu133.sh ]; then step ncu $P bash $P/ncu133.sh $PH; fi
echo "DONE $(date +%FT%T%z)" > $STATUS
log "chain $PH done"
