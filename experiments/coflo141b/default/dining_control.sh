#!/bin/bash
# dining_control.sh: detached: whether the .23 dB that the Dining Room loses on the new partition are the partition's or the training's: (old) the partition before with the mended answers and the same training as right_1; (two) the new
# partition with another seed (placements, start and order of the records). Side by side, at most 8.8 GB each.
. $(dirname $0)/env.sh; S=$D/dining.status; say() { echo "$* $(date +%T)" >> $S; }; export COFLO150_SCENE=$F/dining/scene COFLO150_RESPONSES=$F/dining/responses; say "control START pid $$"
one() { name=$1; tree=$2; seed=$3; out=$D/trained/dining/$name; mkdir -p $out; for try in 1 2 3; do (cd $D/dining; PYTHONPATH=$D/dining:$F:$tree COFLO150_DEVICE=.44 timeout 14000 $PY -u -B train_dining.py $out --set "kind=\"plain\"" "config={}" steps_per_record=4 seed=$seed >> $out/out.log 2>&1); c=$?; say "control: train $name try $try exit $c"; [ $c = 0 ] && return 0; sleep 10; done; }
one right_old_1 $F/tree_rule 1500 & a=$!; sleep 40; one right_2 $T 2500 & b=$!; wait $a $b; say "ALL DONE dining control"
