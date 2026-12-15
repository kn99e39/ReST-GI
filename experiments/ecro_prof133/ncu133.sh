#!/bin/bash
# WL133 Nsight Compute step (called by chain133.sh with the phase as $1; environment inherited).
# 1) probe: can this user read GPU performance counters WITHOUT any system change? (no registry /
#    driver / admin change is made; ERR_NVGPUCTRPERM => 'unsupported', analytical bounds are used instead)
# 2) only if permitted: a small metric set on ONE late NVTX iteration of each nsys-mode workload.
set -u
PH=${1:-dev}
REPO=C:/Projects/ReST-GI
P=$REPO/experiments/ecro_prof133
PYN=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe
PYL=$REPO/external/8dna26/.venv-cu128/Scripts/python.exe
NCU="C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.2.0/target/windows-desktop-win7-x64/ncu.exe"
if [ "$PH" = prim ]; then O=$REPO/results/prof133/primary; else O=$REPO/results/prof133/dev; fi
D=$O/ncu; mkdir -p $D
MET=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,launch__block_size
cat > $D/probe_kernel.py <<'EOF'
import torch
a = torch.randn(1024, 1024, device='cuda'); b = a @ a; torch.cuda.synchronize(); print('probe ok', float(b.sum()))
EOF
"$NCU" --version > $D/version.log 2>&1; echo "version rc=$?" >> $D/version.log
"$NCU" --list-sets > $D/list_sets.log 2>&1; echo "list-sets rc=$?" >> $D/list_sets.log
"$NCU" --metrics $MET --csv --target-processes all $PYL $D/probe_kernel.py > $D/probe.log 2>&1; RC=$?
echo "probe rc=$RC" >> $D/probe.log
if [ $RC -ne 0 ] && ! grep -q "sm__throughput" $D/probe.log; then
  echo "unsupported: ncu.exe exits rc=$RC without output (dev 2026-12-15: 0xC0000409 = -1073740791 on --list-sets / --query-metrics / profiling; --version works); no installation or system change made" > $D/status.txt
  exit 0
fi
if grep -q "ERR_NVGPUCTRPERM" $D/probe.log; then
  echo "unsupported ERR_NVGPUCTRPERM (counter access restricted to administrators; no system change made)" > $D/status.txt
  exit 0
fi
if ! grep -q "sm__throughput" $D/probe.log; then
  echo "unsupported (probe produced no metrics; see probe.log)" > $D/status.txt
  exit 0
fi
echo "permitted" > $D/status.txt
# one late iteration per workload; NVTX range names contain '/', so regex include is used
run() {  # run NAME PY SCRIPT MODE NVTX_REGEX
  "$NCU" --nvtx --nvtx-include "regex:$5" --metrics $MET --csv --page raw --target-processes all \
    $2 -u $P/$3 $4 $D/$1_done.json > $D/$1.csv 2> $D/$1.err
  echo "$1 rc=$?" >> $D/status.txt
}
run native_lr3 $PYN native133.py nsys 'iter4/.*'
run h2_e2      $PYL h2_133.py   nsys 'iter5/.*'
run opt_sph    $PYL opt133.py   nsys 'iter2/.*'
