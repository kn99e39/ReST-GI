#!/bin/bash
# second.sh: detached, LabServer69: worklog 140E: the trainings beside the light of worker.sh, on the merged code (27b14141, tree ``merged``): a few steps on many placements as a trial, the first stage of the three scenes again on the repaired form factors
# (light of before), then the second stage of each scene when its light is there: 1,500 placements, 6,000 steps, seed 1.
. $HOME/rest_coflo140/dev/ship/work/env.sh; D=$HOME/rest_coflo140/dev/at140e; ST=$D/many.status; say() { echo "$* $(date +%T)" >> $ST; }; say "START second pid $$"; X=$D/merged; mkdir -p $D/out; cd $X/experiments/coflo140e
export SHIPS_KEPT=$D/kept COFLO158_PARTS=$HOME/rest_coflo140/dev/ship/parts PYTHONPATH=$X:$X/experiments/coflo140 COFLO158_DEVICE=.44; (while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!
used() { nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; }; n() { ls $D/light/$1/$2 2>/dev/null | grep -c 'pt$'; }
train() { w=$1; o=$2; shift 2; touch $D/hold; until [ $(used) -lt 13000 ]; do sleep 1; done; for try in 1 2 3; do timeout 9000 $PY -u -B train.py $w $D/light $D/trained/$w/$o "$@" >> $D/out/train_${w}_$o.log 2>&1; c=$?; say "train $w $o try $try exit $c: $(grep '"check"' $D/trained/$w/$o/train.log | tail -1 | cut -c1-230)"; [ $c = 0 ] && break; sleep 5; done; }     # (the extra workers go while a training runs)
until [ $(n original held) = 8 ] && [ $(n original many) -ge 40 ]; do sleep 3; done; rm -f $D/trained/original/trial/last.ckpt; train original trial --set many --count 40 --seed 9 --with steps=24 check_every=12 held=2 warmup=4
for w in original pillars floor; do train $w rest_2 --set rest --count 64 --seed 1 --with steps=3000 check_every=500; done
for w in original pillars floor; do until [ $(n $w many) = 1500 ] && [ $(n $w held) = 8 ]; do rm -f $D/hold; sleep 5; done; train $w many_1 --set many --count 1500 --seed 1; sha256sum $D/trained/$w/many_1/generator.pt >> $ST; done
kill $keep; rm -f /tmp/transgi_yield $D/hold; say "ALL DONE second"
