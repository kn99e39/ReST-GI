#!/bin/bash
# WL119B (D01B) pre-freeze memory re-probe 2 (development; not evidence): the lens srcan unit at the frozen budget with float32
# chain-stream accumulators (srcan_b ACC_DTYPE), alone on the GPU; nvidia-smi peak (1 s) and the numerical difference of its arrays to
# the float64-accumulator run of re-probe 1 (max relative differences only: no decision field is printed).
#   bash reprobe2_b.sh NEWROOT REPROBE1ROOT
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
echo "START $(date '+%F %T') commit=$(cat ../../COMMIT 2>/dev/null || echo none)" >> "$LOG"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$R/mem_srcan_lens_L1.txt" 2>/dev/null &
MON=$!
t0=$(date +%s.%N)
if $PY srcan_b.py "$R" lens 1 > "$R/out_srcan_lens_L1.txt" 2>&1; then rc=0; else rc=$?; fi
t1=$(date +%s.%N)
kill $MON 2>/dev/null; wait $MON 2>/dev/null
echo "srcan_lens_L1 rc=$rc s=$(echo "$t1 - $t0" | bc) peak_mib=$(sort -n "$R/mem_srcan_lens_L1.txt" | tail -1)" >> "$LOG"
$PY -c "
import json, numpy as np
a = json.load(open('$P1/C/srcan_lens_L1.json')); b = json.load(open('$R/C/srcan_lens_L1.json'))
print('torch peak MiB', a.get('gpu_mem_peak_mib'), '->', b.get('gpu_mem_peak_mib'), 't_total', a.get('t_total_s'), '->', b.get('t_total_s'))
for f in ('f1exact_lens_L1.npz', 'dict_lens.npz'):
    za, zb = np.load('$P1/C/' + f), np.load('$R/C/' + f)
    for k in za.files:
        x, y = za[k].astype(np.float64), zb[k].astype(np.float64)
        if x.shape != y.shape or x.size < 2:
            continue
        d = np.abs(x - y).max() / max(np.abs(x).max(), 1e-300)
        print(f, k, x.shape, 'max |diff| / max |a| = %.2e' % d)
" >> "$LOG" 2>&1
echo "END $(date '+%F %T')" >> "$LOG"
touch "$R/PROBEDONE"
