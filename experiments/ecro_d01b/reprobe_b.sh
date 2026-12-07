#!/bin/bash
# WL119B (D01B) pre-freeze memory re-probe (development; not evidence): the Stage C srcan units of the lens and the sphere at the frozen
# budget, after the GPU memory change (srcan batches 32 -> 16, Dr.Jit malloc cache flushed per chain chunk, torch expandable segments),
# sequentially on an otherwise idle GPU, with wall time, nvidia-smi peak memory and the outputs of the first probe for comparison.
#   bash reprobe_b.sh NEWROOT FIRSTPROBEROOT
set -E -o pipefail
R=$1; P1=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$R"/A "$R"/B "$R"/C "$R"/D "$R"/E
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
cp -n "$P1"/C/exc2.npz "$R/C/" 2>/dev/null || true
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 D01_LOOP_RECORD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$R/probe.log
run() {   # run NAME CMD...: wall time + peak GPU memory (nvidia-smi sampled every 1 s)
  local name=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$R/mem_$name.txt" 2>/dev/null &
  local mon=$!
  local t0=$(date +%s.%N)
  if "$@" > "$R/out_$name.txt" 2>&1; then rc=0; else rc=$?; fi
  local t1=$(date +%s.%N)
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$name rc=$rc s=$(echo "$t1 - $t0" | bc) peak_mib=$(sort -n "$R/mem_$name.txt" | tail -1)" >> "$LOG"
}
echo "START $(date '+%F %T') commit=$(cat ../../COMMIT 2>/dev/null || echo none)" >> "$LOG"
run srcan_lens_L1 $PY srcan_b.py "$R" lens 1
run srcan_sph_L1  $PY srcan_b.py "$R" sph 1
run compare       $PY -c "
import json
for o in ('lens', 'sph'):
    a = json.load(open('$P1/C/srcan_' + o + '_L1.json')); b = json.load(open('$R/C/srcan_' + o + '_L1.json'))
    keys = ('C1_qualified', 'eps16_spread', 'S2_selection', 'C6_nonlocal_exit_share_median', 'valid_frac', 'probe_replica_noise_rel_l1')
    print(o, 'torch peak MiB', a.get('gpu_mem_peak_mib'), '->', b.get('gpu_mem_peak_mib'), 't_total', a.get('t_total_s'), '->', b.get('t_total_s'))
    for k in keys:
        print('  ', k, a.get(k) == b.get(k), str(a.get(k))[:120], '|', str(b.get(k))[:120])
    qa, qb = a.get('C1_qualification') or {}, b.get('C1_qualification') or {}
    print('   C1 bin', (qa.get('bin') or {}).get('q90'), (qb.get('bin') or {}).get('q90'), 'flux', (qa.get('flux') or {}).get('pooled'), (qb.get('flux') or {}).get('pooled'))
"
echo "END $(date '+%F %T')" >> "$LOG"
touch "$R/PROBEDONE"
