#!/bin/bash
# WL139A dev on LabServer69: v7 = v2 configuration trained 80 k steps; per-address product apply + score once the
# WL139 sss operators file has arrived (marker results/coflo139/phase_c/sss_operators.ok)
set -E
R=$HOME/rest_coflo139a/repo
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
O=$R/results/coflo139a/atom_v7
mkdir -p $O
cp $R/results/coflo139a/diag_medium/sss_0_h*.npz $O/
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > $O/gpu.csv 2>&1 &
GPUPID=$!
trap 'kill $GPUPID 2>/dev/null' EXIT
echo "train $(date +%T)" > $O/chain.status
(cd $R/experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py train_atom $O steps=80000 v=2 > $O/train.log 2>&1) || { echo "fail train $(date +%T)" >> $O/chain.status; exit 1; }
echo "wait_operators $(date +%T)" >> $O/chain.status
while [ ! -f $R/results/coflo139/phase_c/sss_operators.ok ]; do sleep 20; done
echo "apply $(date +%T)" >> $O/chain.status
(cd $R/experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py atom $O product=1 > $O/atom.log 2>&1 && PYTHONUTF8=1 $PY diag_medium.py score $O > $O/score.log 2>&1) || { echo "fail apply $(date +%T)" >> $O/chain.status; exit 1; }
echo "exit 0 $(date +%T)" >> $O/chain.status
