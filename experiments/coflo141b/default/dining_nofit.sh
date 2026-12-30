#!/bin/bash
# dining_nofit.sh: detached: the Dining Room on the partition with both exceptions off and no fitted averaging length, trained as right_1 (first seed)
. $(dirname $0)/env.sh; S=$D/dining.status; say() { echo "$* $(date +%T)" >> $S; }; export COFLO150_SCENE=$F/dining/scene COFLO150_RESPONSES=$F/dining/responses; X=$D/tree_nofit; out=$D/trained/dining/nofit_1; mkdir -p $out; say "nofit START pid $$"
for try in 1 2 3; do (cd $D/dining; PYTHONPATH=$D/dining:$F:$X COFLO150_DEVICE=.44 timeout 9000 $PY -u -B train_dining.py $out --set "kind=\"plain\"" "config={}" steps_per_record=4 >> $out/out.log 2>&1); c=$?; say "nofit: train try $try exit $c"; [ $c = 0 ] && break; sleep 10; done; say "ALL DONE dining nofit"
