#!/bin/bash
# WL139A dev: v7 = v2 configuration (product form) trained 80 k steps, applied with the per-address product deposit
# (detached through the Task Scheduler)
set -E
cd /c/Projects/ReST-GI
PY=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe
O=results/coflo139a/atom_v7
mkdir -p $O
cp results/coflo139a/diag_medium/sss_0_h*.npz $O/
echo "train $(date +%H:%M:%S)" > $O/chain.status
(cd experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py train_atom ../../$O steps=80000 v=2 > ../../$O/train.log 2>&1) || { echo "fail train $(date +%H:%M:%S)" >> $O/chain.status; exit 1; }
echo "apply $(date +%H:%M:%S)" >> $O/chain.status
(cd experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py atom ../../$O product=1 > ../../$O/atom.log 2>&1 && PYTHONUTF8=1 $PY diag_medium.py score ../../$O > ../../$O/score.log 2>&1) || { echo "fail apply $(date +%H:%M:%S)" >> $O/chain.status; exit 1; }
echo "exit 0 $(date +%H:%M:%S)" >> $O/chain.status