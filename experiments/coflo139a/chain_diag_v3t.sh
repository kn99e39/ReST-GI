#!/bin/bash
# WL139A dev: hybrid diagnosis of the v3 kernel with tent-conditioned sampling (detached through the Task Scheduler)
set -E
cd /c/Projects/ReST-GI
PY=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe
O=results/coflo139a/atom_v3t
echo "start $(date +%H:%M:%S)" > $O/chain.status
PYTHONUTF8=1 $PY experiments/coflo139a/atomdiag.py C:/Projects/ReST-GI/results/coflo139a/atom_v3 $O/atomdiag.json > $O/atomdiag.log 2>&1
echo "exit $? $(date +%H:%M:%S)" >> $O/chain.status
