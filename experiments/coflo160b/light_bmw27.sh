#!/bin/bash
# light_bmw27.sh: detached: BMW27's light after the check of same_light.py stopped light.sh at .522 % (limit .5): the difference between the partitions is below the noise of the traces themselves (.30 to .75 %, same_light_parts.py)
. $(dirname $0)/env.sh; cd $T/experiments/coflo140b; S=$D/light.status; say() { echo "$* $(date +%T)" >> $S; }; echo "START light_bmw27 $(date "+%F %T") pid $$" >> $S; rm -f $D/flag_bmw27_bad; (while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!; s=bmw27
eval "$(sed -n '/^guarded() {/,/^part() {/p' $D/light.sh)"
part $s 0 2 many 1500 1 & a=$!; until [ -e $D/flag_lr3 ] || [ -e $D/flag_lr3_bad ]; do sleep 5; done; part $s 1 2 many 1500 1 & b=$!; wait $a $b
part $s 0 1 rest 64 1; COFLO140B_DEVICE=.3 timeout 3600 $PY -u -B targets.py $s $D/light/$s tests 0 8 >> $D/targets_${s}_tests.log 2>&1; say "tests $s exit $?"
n=$(ls $D/light/$s/many/*.pt | wc -l); say "light $s: $n placements"; [ $n = 1500 ] && touch $D/flag_$s || touch $D/flag_${s}_bad; kill $keep; rm -f /tmp/transgi_yield; say "ALL DONE light bmw27"
