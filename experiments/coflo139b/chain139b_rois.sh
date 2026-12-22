#!/bin/bash
# WL139B: contact ROI of sss:0 after the main chain (detached)
R=$HOME/rest_coflo139a/repo
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
O=$R/results/coflo139b/main
while ! grep -qE "^(exit|fail)" $O/chain.status 2>/dev/null; do sleep 20; done
(cd $R/experiments/coflo139b && PYTHONUTF8=1 $PY rois139b.py $O view=sss:0 > $O/rois.log 2>&1) && echo "rois done $(date +%T)" >> $O/chain.status || echo "rois fail $(date +%T)" >> $O/chain.status
