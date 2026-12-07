#!/bin/bash
# WL119B (D01B) pre-freeze Stage E concurrency probe (development; not evidence): throughput of 4 and of 6 concurrent full-budget fits
# (20k steps) on the full-budget Stage C inputs of the first probe root, with fit seeds the primary run never uses (7, 8, 9), wall time
# per batch and GPU memory; the fit outputs (errors) are not read.
#   bash probefit_b.sh PROBEROOT FITROOT
set -E -o pipefail
P1=$1; R=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$R/E"
for d in A B C D; do ln -sfn "$P1/$d" "$R/$d"; done
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
cp -n "$P1"/E/state_*.npz "$P1"/E/f2o_*.npz "$P1"/E/r2o_*.npz "$R/E/" 2>/dev/null || true
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$R/probefit.log
batch() {   # batch NAME ARMSEED...: run the fits concurrently, log the wall time and peak memory
  local name=$1; shift
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$R/gpu_$name.txt" 2>/dev/null &
  local mon=$!; local t0=$(date +%s.%N); local pids=()
  for as in "$@"; do $PY fit_b.py "$R" fit S ${as%:*} ${as#*:} 20000 > "$R/out_${name}_${as/:/_}.txt" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  local t1=$(date +%s.%N); kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$name n=$# s=$(echo "$t1 - $t0" | bc) util_mean=$(awk -F', ' '{s+=$1; n++} END {printf "%.1f", s/n}' "$R/gpu_$name.txt") peak_mib=$(awk -F', ' '{print $2}' "$R/gpu_$name.txt" | sort -n | tail -1)" >> "$LOG"
}
echo "START $(date '+%F %T')" >> "$LOG"
batch c4 full:7 full:8 exc1a:7 exc1a:8
batch c6 full:9 exc1a:9 orc1a:7 orc1a:8 orc1a:9 exc:7
echo "END $(date '+%F %T')" >> "$LOG"
touch "$R/PROBEDONE"
