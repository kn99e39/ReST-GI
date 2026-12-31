#!/bin/bash
# shelf.sh: detached, LabServer69: worklog 140D, section 7: LR3 with its shelf (WhitePaint_0001) 1 mm before the wall, the scene of worklog 163: light of 8 held and 1,500 placements on the carrier cut for it, the training of train_repaired.sh word for word
# (6,000 steps, seed 1), and the weights of before and the new ones on the held placements and at rest, by patches of the shelf.
. $(dirname $0)/env.sh; H=$D/shelf; cd $H; S=$H/status; say() { echo "$* $(date +%T)" >> $S; }; say "START pid $$"; X=$D/merged; E=$X/experiments/coflo140d; export COFLO140_LR3=$H/scene_lr3_shelf.xml COFLO140B_KEPT=$H/kept COFLO140C_KEPT=$H/kept COFLO140C_DEVICE=.9; new="env PYTHONPATH=$X:$E"
(while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!
guarded() { beat=$1; log=$2; shift 2; touch $beat; "$@" >> $log 2>&1 & p=$!; while kill -0 $p 2>/dev/null; do sleep 3; [ $(( $(date +%s) - $(stat -c %Y $beat) )) -gt 240 ] && { say "STUCK $(basename $beat): ended"; kill -9 $p; }; done; wait $p; }
part() { k=$1; n=$2; shift 2; for try in 1 2 3 4 5; do (cd $T/experiments/coflo140b; COFLO140B_DEVICE=.27 COFLO140B_BEAT=$H/beat_$k guarded $H/beat_$k $H/out/light_$k.log $PY -u -B targets.py lr3 $H/light/lr3 $* $k $n); c=$?; [ $c = 0 ] && return 0; say "light $1 lane $k try $try exit $c"; sleep 5; done; return 1; }
for k in 0 1 2; do part $k 3 held 8 8 & w[$k]=$!; done; wait ${w[*]}; say "held: $(ls light/lr3/held/*.pt | wc -l)"
for k in 0 1 2; do part $k 3 many 1500 1 & w[$k]=$!; done; wait ${w[*]}; n=$(ls light/lr3/many/*.pt | wc -l); say "many: $n"; [ $n = 1500 ] || { kill $keep; say "ENDED: light is missing"; exit 1; }
for try in 1 2 3; do (cd $E; timeout 6000 $new $PY -u -B train.py lr3 $H/light/lr3 $H/trained/shelf_1 --set many --count 1500 --seed 1 --host-gb 26 >> $H/out/train.log 2>&1); c=$?; say "train try $try exit $c: $(grep '"check"' $H/trained/shelf_1/train.log | tail -1 | cut -c1-200)"; [ $c = 0 ] && break; sleep 10; done
sha256sum trained/shelf_1/generator.pt kept/lr3/lr3_carrier.pt >> $S
(cd $E; timeout 600 $new $PY -u -B held.py lr3 $H/light/lr3 $D/trained/lr3/repaired_1/generator.pt $H/trained/shelf_1/generator.pt > $H/out/held.log 2>&1); grep "'all'" out/held.log >> $S
for g in $D/trained/lr3/repaired_1/generator.pt $H/trained/shelf_1/generator.pt; do (cd $E; timeout 600 $new $PY -u -B shelf.py $g 0 > $H/out/rest_$(basename $(dirname $g)).log 2>&1); say "$(basename $(dirname $g)) $(grep '^at rest' $H/out/rest_$(basename $(dirname $g)).log | cut -c1-260)"; done
kill $keep; rm -f /tmp/transgi_yield; say "ALL DONE shelf"
