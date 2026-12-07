#!/bin/bash
# WL119B (D01B) pre-freeze Stage D evaluability pilot (development; not evidence): the remaining gated / contract views (S_VCS, S_VCC,
# LZ_V0) at the frozen budget, with seeds the primary run never uses, so that no primary measurement is previewed: camera seeds k = 2, 3
# and LZ coarse table replicas 2, 3, renamed to s0 / s1 and r0 / r1 inside the pilot root (the analysis reads replica k on seed k).
# 6 concurrent probe processes (the planned Dpr concurrency). Then the view blocks (n_eff, SE kind, contract, table semantics) with the
# current analyzeD_b.py.
#   bash probe3_b.sh PILOTROOT
set -E -o pipefail
R=$1
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$R"/A "$R"/B "$R"/C "$R"/D "$R"/E
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 D01_LOOP_RECORD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$R/probe3.log
echo "START $(date '+%F %T') pilot seeds: camera k = 2, 3; LZ table replicas 2, 3" >> "$LOG"
t0=$(date +%s)
for rep in 2 3; do $PY stageD_b.py "$R" table LZ coarse 1 $rep 65536 16384 >> "$LOG" 2>&1; done
mv "$R/D/tab_LZ_coarse_sub1_r2.npz" "$R/D/tab_LZ_coarse_sub1_r0.npz"
mv "$R/D/tab_LZ_coarse_sub1_r3.npz" "$R/D/tab_LZ_coarse_sub1_r1.npz"
echo "tables_LZ_r2_r3 s=$(( $(date +%s) - t0 ))" >> "$LOG"
: > "$R/plans_p3.jobs"
for v in S_VCS S_VCC LZ_V0; do for k in 2 3; do echo "stageD_b.py $R probe $v $k 512" >> "$R/plans_p3.jobs"; done; done
t1=$(date +%s)
$PY jobs_b.py "$R/plans_p3.jobs" 6 "$R/jobs_p3.log"
echo "probes_6x_concurrent s=$(( $(date +%s) - t1 ))" >> "$LOG"
for v in S_VCS S_VCC LZ_V0; do
  mv "$R/D/pr_${v}_s2.npz" "$R/D/pr_${v}_s0.npz"
  mv "$R/D/pr_${v}_s3.npz" "$R/D/pr_${v}_s1.npz"
  $PY dev_neff_b.py "$R" "$v" "$R/neff_$v.json" > "$R/out_neff_$v.txt" 2>&1
done
echo "END $(date '+%F %T')" >> "$LOG"
touch "$R/P3DONE"
