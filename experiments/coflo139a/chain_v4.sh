#!/bin/bash
# WL139A dev: v4 kernel (angular head conditioned on the exit address and position only); starts after the v3t
# diagnosis chain ends (detached through the Task Scheduler)
set -E
cd /c/Projects/ReST-GI
PY=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe
O=results/coflo139a/atom_v4
mkdir -p $O
echo "wait $(date +%H:%M:%S)" > $O/chain.status
while ! grep -q "^exit" results/coflo139a/atom_v3t/chain.status 2>/dev/null; do sleep 20; done
cp results/coflo139a/diag_medium/sss_0_h*.npz $O/
echo "train $(date +%H:%M:%S)" >> $O/chain.status
(cd experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py train_atom ../../$O steps=40000 v=4 > ../../$O/train.log 2>&1) || { echo "fail train $(date +%H:%M:%S)" >> $O/chain.status; exit 1; }
echo "apply $(date +%H:%M:%S)" >> $O/chain.status
(cd experiments/coflo139a && PYTHONUTF8=1 $PY diag_medium.py atom ../../$O > ../../$O/atom.log 2>&1 && PYTHONUTF8=1 $PY diag_medium.py score ../../$O > ../../$O/score.log 2>&1) || { echo "fail apply $(date +%H:%M:%S)" >> $O/chain.status; exit 1; }
echo "diag $(date +%H:%M:%S)" >> $O/chain.status
PYTHONUTF8=1 $PY experiments/coflo139a/atomdiag.py C:/Projects/ReST-GI/$O $O/atomdiag.json > $O/atomdiag.log 2>&1
echo "exit $? $(date +%H:%M:%S)" >> $O/chain.status
