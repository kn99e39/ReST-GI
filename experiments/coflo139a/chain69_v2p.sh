#!/bin/bash
# WL139A dev on LabServer69: after the v7 chain, re-apply the local v2 kernel with the per-address product deposit
# (cross-machine check of the local atom_v2p row)
set -E
R=$HOME/rest_coflo139a/repo
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
O=$R/results/coflo139a/atom_v2p69
mkdir -p $O
echo "wait $(date +%T)" > $O/chain.status
while ! grep -qE "^(exit|fail)" $R/results/coflo139a/atom_v7/chain.status 2>/dev/null; do sleep 20; done
cp $R/results/coflo139a/diag_medium/sss_0_h*.npz $O/
echo "apply $(date +%T)" >> $O/chain.status
(cd $R/experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py atom $O kernel_dir=$R/results/coflo139a/atom_v2 product=1 > $O/atom.log 2>&1 && PYTHONUTF8=1 $PY diag_medium.py score $O > $O/score.log 2>&1) || { echo "fail apply $(date +%T)" >> $O/chain.status; exit 1; }
echo "exit 0 $(date +%T)" >> $O/chain.status
