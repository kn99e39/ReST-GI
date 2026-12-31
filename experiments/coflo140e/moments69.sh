#!/bin/bash
# moments69.sh: detached, LabServer69, behind second.sh: worklog 140E: the pictures of the two pillar scenes at three moments (moments.py) without learned light, with every order composed and with the weights of the second stage. On the RTX 3090, as the
# owner's RTX 5080 belongs to the baselines on 2026-12-31: pictures, no times.
. $HOME/rest_coflo140/dev/ship/work/env.sh; D=$HOME/rest_coflo140/dev/at140e; ST=$D/moments.status; say() { echo "$* $(date +%T)" >> $ST; }; X=$D/merged; mkdir -p $D/pictures; cd $X/experiments/coflo140e
export SHIPS_KEPT=$D/kept COFLO158_PARTS=$HOME/rest_coflo140/dev/ship/parts PYTHONPATH=$X:$X/experiments/coflo140 COFLO158_DEVICE=.7 SHIPS_REFS=$D/refs
until grep -q "ALL DONE second" $D/many.status; do sleep 5; done
for w in pillars floor; do for way in none orders $D/trained/$w/many_1/generator.pt; do n=$(basename $(dirname $way)); [ $n = . ] && n=$way
  timeout 900 $PY -u -B moments.py $w $D/pictures/${w}_moments_$n.npz $way > $D/pictures/${w}_$n.log 2>&1; say "$w $n exit $?: $(grep blocks $D/pictures/${w}_$n.log | sed 's/.*frame/frame/' | tr '\n' ';')"; done; done; say "ALL DONE moments"
