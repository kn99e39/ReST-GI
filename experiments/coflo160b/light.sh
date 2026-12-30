#!/bin/bash
# light.sh: detached: the traced light of LR3 and BMW27 on the partition of 141B: held placements first, then the check that every surface has the light that it had, then the 1,500 of the training and the tests
. $(dirname $0)/env.sh; cd $T/experiments/coflo140b; S=$D/light.status; say() { echo "$* $(date +%T)" >> $S; }; echo "START $(date "+%F %T") pid $$" >> $S; (while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!
guarded() { beat=$1; most=$2; log=$3; shift 3; touch $beat; "$@" >> $log 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do sleep 5; [ $(( $(date +%s) - $(stat -c %Y $beat) )) -gt $most ] && { say "STUCK $(basename $beat): ended"; kill -9 $p; }; done; wait $p; }
part() { s=$1; k=$2; n=$3; shift 3; for try in 1 2 3 4 5 6; do COFLO140B_DEVICE=.3 COFLO140B_BEAT=$D/beat_${s}_$k guarded $D/beat_${s}_$k 300 $D/targets_${s}_lane$k.log $PY -u -B targets.py $s $D/light/$s $* $k $n; c=$?; say "light $s lane $k $1 try $try exit $c"; [ $c = 0 ] && return 0; sleep 5; done; return 1; }
scene() { s=$1; other=$2; part $s 0 2 held 8 8 & a=$!; part $s 1 2 held 8 8 & b=$!; wait $a $b
  $PY -B $D/same_light.py $s $O/kept $O/light/$s $D/kept $D/light/$s > $D/same_light_$s.log 2>&1; c=$?; say "same light $s exit $c: $(tail -n 1 $D/same_light_$s.log)"; [ $c = 0 ] || { touch $D/flag_${s}_bad; return 1; }
  part $s 0 2 many 1500 1 & a=$!; if [ $s = bmw27 ]; then until [ -e $D/flag_lr3 ] || [ -e $D/flag_lr3_bad ]; do sleep 5; done; fi; part $s 1 2 many 1500 1 & b=$!; wait $a $b
  part $s 0 1 rest 64 1; COFLO140B_DEVICE=.3 timeout 3600 $PY -u -B targets.py $s $D/light/$s tests 0 8 >> $D/targets_${s}_tests.log 2>&1; say "tests $s exit $?"
  n=$(ls $D/light/$s/many/*.pt | wc -l); say "light $s: $n placements"; [ $n = 1500 ] && touch $D/flag_$s || touch $D/flag_${s}_bad; }
( scene lr3 ) & A=$!; ( scene bmw27 ) & B=$!; wait $A $B; kill $keep; rm -f /tmp/transgi_yield; say "ALL DONE light"
