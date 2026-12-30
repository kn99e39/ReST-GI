#!/bin/bash
# first.sh SCENE..: detached, LabServer69: worklog 140E, first stage: the ship at frame 0 alone. For every scene named, when its flag go_<scene> is there: the light of 64 records (packets of their own each) and of one held record in two halves,
# then 3,000 steps. The light is traced beside LR3's training of worklog 140D when at most 19 GB of the card are taken, the training
# begins after it at 11 GB; never beside more (a full card stops Dr.Jit 0.4.6 for good).
. $HOME/rest_coflo140/dev/ship/work/env.sh                              # (first: it sets S and T of its own)
D=$HOME/rest_coflo140/dev/at140e; ST=$D/first.status; say() { echo "$* $(date +%T)" >> $ST; }; say "START pid $$: $*"; X=$D/canon; E=$X/experiments/coflo140e
export SHIPS_KEPT=$D/kept COFLO158_PARTS=$HOME/rest_coflo140/dev/ship/parts PYTHONPATH=$X:$X/experiments/coflo140; (while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!
used() { nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; }
L=$HOME/rest_coflo140/dev/at140d/train.status
for w in "$@"; do until [ -e $D/go_$w ]; do sleep 5; done; until grep -q "smoke lr3 exit 0" $L && [ $(used) -lt 19300 ]; do sleep 5; done; cd $E; mkdir -p $D/out
  COFLO158_DEVICE=.2 timeout 1500 $PY -u -B light.py $w $D/light rest_held 1 2 > $D/out/light_held_$w.log 2>&1; say "held light $w exit $?: $(grep noise $D/out/light_held_$w.log | cut -c1-150)"
  COFLO158_DEVICE=.2 timeout 3000 $PY -u -B light.py $w $D/light rest 64 1 > $D/out/light_$w.log 2>&1; c=$?; say "light $w exit $c"; [ $c = 0 ] || continue
  until grep -q "train lr3 try . exit 0" $L && [ $(used) -lt 11300 ]; do sleep 5; done
  for try in 1 2; do COFLO158_DEVICE=.44 timeout 6000 $PY -u -B train.py $w $D/light $D/trained/$w/rest_1 --set rest --count 64 --seed 1 --with steps=3000 check_every=500 >> $D/out/train_$w.log 2>&1; c=$?; say "train $w try $try exit $c"; [ $c = 0 ] && break; sleep 5; done
  sha256sum $D/trained/$w/rest_1/generator.pt >> $ST; done
kill $keep; say "ALL DONE first"
