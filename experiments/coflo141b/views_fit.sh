#!/bin/bash
# views_fit.sh: 141B, on LabServer69: the patches as the cameras see them, before, without the exceptions, now: LR3, the Spaceship, Lego. Waits until 9 GB of the card are free.
B=$HOME/rest_coflo140/dev/b141; . $HOME/rest_coflo140/dev/free/env.sh; cd $B; S=$B/status_views
until grep -q "tests lr3" $HOME/rest_coflo140/dev/at160b/train.status; do sleep 5; done                                  # (not beside the tracing of LR3: a full card stops Dr.Jit 0.4.6 for good)
room() { until [ $(( 24576 - $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) )) -gt 9000 ]; do sleep 3; done; }
v() { room; PYTHONPATH=$B/tree timeout 600 $PY -u -B views.py $2 views/$1_fit.npz carriers/${1}_now.pt carriers/${1}_both.pt carriers/${1}_fit.25.pt > views/$1_fit.log 2>&1; echo "views $1 exit $? $(date +%T)" >> $S; }
v lr3 $HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml; v ship $HOME/rest_coflo140/repo/datasets/Spaceship/scene.xml
R=$B/lego; X=$R/code; E=$X/experiments; export COFLO144_LEGO=$R/scene COFLO159_PARTS=$R/parts COFLO159_DEVICE=.25 PYTHONPATH=$X:$E/coflo159:$E/coflo144:$E/coflo140:$E/coflo158
for k in same both fit; do room; mkdir -p views/lego_$k; COFLO159_KEPT=$R/kept_$k timeout 900 $PY -u -B $E/coflo159/partition.py views/lego_$k > views/lego_$k.log 2>&1; echo "views lego $k exit $? $(date +%T)" >> $S; done
echo "ALL DONE views" >> $S
