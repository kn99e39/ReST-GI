#!/bin/bash
# pictures2.sh: 141B, the Dining Room and the Spaceship on the partitions, on LabServer69 (what pictures.sh does for LR3 and BMW27): dining_exact.py and ship_plain.py
B=$HOME/rest_coflo140/dev/b141; F=$HOME/rest_coflo140/dev/free; . $F/env.sh; cd $B; S=$B/status; X=$B/tree; E=$X/experiments; mkdir -p out kept
export COFLO150_SCENE=$F/dining/scene COFLO150_RESPONSES=$F/dining/responses COFLO150_DEVICE=.8 COFLO153_REFERENCE=$B/refs/mitsuba_8192.npz
until grep -q "ALL DONE pictures" $S; do sleep 3; done
for v in "$@"; do PYTHONPATH=$E/coflo140c:$F/dining:$E/coflo152:$E/coflo150a:$E/coflo154:$E/coflo153:$E/coflo150b:$E/coflo151:$E/coflo140:$X timeout 900 $PY -u -B with_carrier.py carriers/dining_$v.pt $B/dining_exact.py out/dining_$v > out/dining_$v.log 2>&1; echo "pictures dining $v exit $? $(date +%T)" >> $S; done
echo "ALL DONE pictures2" >> $S
