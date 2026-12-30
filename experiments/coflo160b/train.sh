#!/bin/bash
# train.sh: detached: worklog 160B on the partition of 141B: the present generator, the one with relative geometry, and the label alone as a control, each with seed 1 and the same 1,500 placements; LR3 beside BMW27's light, BMW27 when its light is there
. $(dirname $0)/env.sh; cd $D; S=$D/train.status; say() { echo "$* $(date +%T)" >> $S; }; echo "START $(date "+%F %T") pid $$" >> $S; (while sleep 20; do touch /tmp/transgi_yield; done) & keep=$!
one() { s=$1; name=$2; kind=$3; config=$4; share=$5; host=$6; small=$7; out=$D/trained/$s/$name; mkdir -p $out; [ -f $out/generator.pt ] && return 0
  for try in 1 2 3; do COFLO140B_DEVICE=$share timeout 14000 $PY -u -B train_kind.py $s $D/light/$s $out --set many --count 1500 --seed 1 --host-gb $host --kind $kind --config "$config" ${small:+--small $small} >> $out/out.log 2>&1; c=$?; say "train $s $name try $try exit $c"; [ $c = 0 ] && return 0; sleep 5; done; return 1; }
scene() { s=$1; share=$2; host=$3; small=$4; n=$5; until [ -e $D/flag_$s ]; do [ -e $D/flag_${s}_bad ] && { say "$s: no light"; return 1; }; sleep 5; done
  mkdir -p data/seen; COFLO140B_DEVICE=.3 timeout 1500 $PY -u -B $T/experiments/coflo140b/partition.py $s data/seen/partition_$s.npz "$n" > out/partition_$s.log 2>&1; say "partition $s exit $?"
  $PY -B rest_truth.py $s > out/rest_$s.log 2>&1; say "rest $s exit $?: $(tail -n 1 out/rest_$s.log)"
  for k in plain relative labelled; do one $s ${k}_1 $k '{}' $share $host $small; done
  g=$D/trained/$s; COFLO140B_DEVICE=$share timeout 1800 $PY -u -B tests.py $s out/tests_${s}_1.json $(for k in plain_1 relative_1 labelled_1; do [ -f $g/$k/generator.pt ] && echo $k=$g/$k/generator.pt; done) > out/tests_${s}_1.log 2>&1; say "tests $s exit $?"; }
scene lr3 .38 12 "" "sofa 40 cm;table 50 cm"; [ -e $D/flag_bmw27 ] || say "waiting for the light of bmw27"
scene bmw27 .72 26 .04 "one car 10 % of its length;one car turned 15 degrees"
kill $keep; rm -f /tmp/transgi_yield; say "ALL DONE train"
