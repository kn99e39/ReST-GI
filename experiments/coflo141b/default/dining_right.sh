#!/bin/bash
# dining_right.sh PID: detached: the Dining Room on the new partition again, with right answers: teach.taught wrote every order over one incident state and left the source state's mark of the patches without light (``unlit``) on it, so that
# from the third order on these patches sent nothing (b_3 .. b_6: 14.9, 3.7, 1.0, .3 in place of 19.9, 6.8, 2.5, 1.0). 1,500 placements of four steps, as in worklog 150. BMW27's next training (train.sh, PID) waits for that long.
. $(dirname $0)/env.sh; S=$D/dining.status; say() { echo "$* $(date +%T)" >> $S; }; p=$1; grep -q train.sh /proc/$p/cmdline || { say "dining_right: $p is not train.sh"; exit 1; }
kill -STOP $p; say "right: BMW27's next training waits"; while pgrep -f "[t]rain_kind.py bmw27" > /dev/null; do sleep 2; done
export COFLO150_SCENE=$F/dining/scene COFLO150_RESPONSES=$F/dining/responses; out=$D/trained/dining/right_1; mkdir -p $out; say "right START"
for try in 1 2 3; do (cd $D/dining; PYTHONPATH=$D/dining:$F:$T COFLO150_DEVICE=.6 timeout 9000 $PY -u -B train_dining.py $out --set "kind=\"plain\"" "config={}" steps_per_record=4 >> $out/out.log 2>&1); c=$?; say "right: train dining try $try exit $c"; [ $c = 0 ] && break; sleep 10; done
kill -CONT $p; say "ALL DONE dining right"
