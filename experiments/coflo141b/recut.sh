#!/bin/bash
# recut.sh: 141B, partitions of four scenes on LabServer69: as they are (now), without line_piece (piece), without both exceptions (both)
B=$HOME/rest_coflo140/dev/b141; X=$HOME/rest_coflo140/dev/ship/tree_final; F=$HOME/rest_coflo140/dev/free; . $F/env.sh; export PYTHONPATH=$X MI_DEFAULT_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=1; cd $B; S=$B/status
export COFLO150_SCENE=$F/dining/scene COFLO150_RESPONSES=$F/dining/responses COFLO150_DEVICE=.4
mkdir -p carriers; ln -sf $F/kept/lr3/lr3_carrier.pt carriers/lr3_now.pt; ln -sf $F/kept/bmw27/bmw27_carrier.pt carriers/bmw27_now.pt; ln -sf $HOME/rest_coflo140/dev/ship/kept/spaceship_glass_256/spaceship_carrier.pt carriers/ship_now.pt
[ -f carriers/dining_now.pt ] || PYTHONPATH=$F/dining:$X $PY -u -B keep_dining.py carriers/dining_now.pt > keep_dining.log 2>&1
for s in lr3 dining ship bmw27; do for v in "piece 0 1" "both 0 inf"; do set -- $v; [ -f carriers/${s}_$1.pt ] || timeout 1500 $PY -u -B recut.py carriers/${s}_now.pt carriers/${s}_$1.pt $2 $3 >> recut.log 2>&1; echo "recut $s $1 exit $? $(date +%T)" >> $S; done; done
echo "ALL DONE recut $(date +%T)" >> $S
