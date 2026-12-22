#!/bin/bash
# WL139A dev: per-address product deposit (AtomMediumOperator address_product) with the v2 and v1 product-form
# kernels, applied to s and scored (detached through the Task Scheduler)
set -E
cd /c/Projects/ReST-GI
PY=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe
S=results/coflo139a/chain_product.status
echo "start $(date +%H:%M:%S)" > $S
for v in 2 1; do
  O=results/coflo139a/atom_v${v}p
  mkdir -p $O
  cp results/coflo139a/diag_medium/sss_0_h*.npz $O/
  echo "apply v$v $(date +%H:%M:%S)" >> $S
  (cd experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py atom ../../$O kernel_dir=../../results/coflo139a/atom_v$v product=1 > ../../$O/atom.log 2>&1 && PYTHONUTF8=1 $PY diag_medium.py score ../../$O > ../../$O/score.log 2>&1) || { echo "fail v$v $(date +%H:%M:%S)" >> $S; }
done
echo "exit $(date +%H:%M:%S)" >> $S