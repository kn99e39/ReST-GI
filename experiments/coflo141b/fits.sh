#!/bin/bash
# fits.sh KAPPA..: 141B: both exceptions away, and the averaging length held to the radius of a part (tree_fit): partitions of the four scenes and their lines
B=$HOME/rest_coflo140/dev/b141; . $HOME/rest_coflo140/dev/free/env.sh; cd $B; export PYTHONPATH=$B/tree_fit OMP_NUM_THREADS=1
for k in "$@"; do for s in dining lr3 bmw27 ship; do LINE_FIT=$k timeout 600 $PY -u -B recut.py carriers/${s}_now.pt carriers/${s}_fit$k.pt 0 inf 14 >> recut.log 2>&1; $PY -B meshlines.py carriers/${s}_fit$k.pt lines/${s}_fit$k.json > lines/${s}_fit$k.log 2>&1; echo "fit $k $s $(date +%T)" >> $B/status_fit; done; done; echo "ALL DONE fit $*" >> $B/status_fit
