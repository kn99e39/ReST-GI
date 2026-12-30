#!/bin/bash
# view_lego_fit.sh: detached: Lego's patches on the present partition again (views_fit.sh ended for memory at a quarter of the card), when the Dining Room's training is done
B=$HOME/rest_coflo140/dev/b141; . $HOME/rest_coflo140/dev/free/env.sh; cd $B; until grep -q "ALL DONE dining" $HOME/rest_coflo140/dev/at160b/dining.status; do sleep 3; done
R=$B/lego; X=$R/code; E=$X/experiments; export COFLO144_LEGO=$R/scene COFLO159_PARTS=$R/parts COFLO159_DEVICE=.4 PYTHONPATH=$X:$E/coflo159:$E/coflo144:$E/coflo140:$E/coflo158
COFLO159_KEPT=$R/kept_fit timeout 900 $PY -u -B $E/coflo159/partition.py views/lego_fit > views/lego_fit.log 2>&1; echo "again: views lego fit exit $? $(date +%T)" >> $B/status_views
