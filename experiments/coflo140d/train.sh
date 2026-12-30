#!/bin/bash
# train.sh: detached, LabServer69: worklog 140D: the present generator of LR3 and of BMW27 on the merged partition of 141B with the inputs of the present code (canon, commit in its COMMIT): how far these inputs are from those of the former trainings,
# a training of a few steps, then the training (6,000 steps, seed 1). LR3 beside BMW27's light when the first stage of the original Spaceship (worklog 140E) is over; the pillar scenes after it; BMW27 when its light is there and nothing else runs.
. $(dirname $0)/env.sh; cd $D; S=$D/train.status; say() { echo "$* $(date +%T)" >> $S; }; say "START pid $$"; X=$D/canon; export COFLO140C_KEPT=$D/kept; new="env PYTHONPATH=$X:$X/experiments/coflo140d"; E=$X/experiments/coflo140d
wait_for() { until [ -e $D/flag_$1 ]; do [ -e $D/flag_${1}_bad ] && { say "$1: no light"; return 1; }; sleep 5; done; }
scene() { s=$1; share=$2; host=$3; wait_for $s || return 1
  (cd $E; COFLO140C_DEVICE=$share timeout 900 $new $PY -u -B inputs.py $s $D/out/inputs_${s}_new.pt > $D/out/inputs_${s}_new.log 2>&1); say "inputs $s, present code, exit $?"
  (cd $E; COFLO140D_OLD=1 COFLO140B_DEVICE=$share PYTHONPATH=$T:$T/experiments/coflo140b timeout 900 $PY -u -B inputs.py $s $D/out/inputs_${s}_old.pt > $D/out/inputs_${s}_old.log 2>&1); say "inputs $s, former code, exit $?"
  (cd $E; $PY -B inputs.py --compare $D/out/inputs_${s}_old.pt $D/out/inputs_${s}_new.pt > $D/out/inputs_$s.txt 2>&1); say "inputs $s compared: $(tail -n 1 $D/out/inputs_$s.txt | cut -c1-200)"
  (cd $E; COFLO140C_DEVICE=$share timeout 1200 $new $PY -u -B train.py $s $D/light/$s $D/trained/$s/smoke --set many --count 1500 --seed 9 --with steps=24 check_every=12 held=2 warmup=4 > $D/out/smoke_$s.log 2>&1); c=$?; say "smoke $s exit $c"; [ $c = 0 ] || return 1
  for try in 1 2 3; do (cd $E; COFLO140C_DEVICE=$share timeout 14000 $new $PY -u -B train.py $s $D/light/$s $D/trained/$s/present_1 --set many --count 1500 --seed 1 --host-gb $host >> $D/out/present_$s.log 2>&1); c=$?; say "train $s try $try exit $c"; [ $c = 0 ] && break; sleep 10; done
  sha256sum $D/trained/$s/present_1/generator.pt >> $S; }
N=$HOME/rest_coflo140/dev/at140e; used() { nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; }
until grep -q "train original try 1 exit 0\|train original try 2" $N/first.status; do sleep 3; done; until [ $(used) -lt 11300 ]; do sleep 3; done
scene lr3 .38 12; touch $N/go_pillars; until grep -q "ALL DONE first" $N/first.status; do sleep 5; done; until [ $(used) -lt 3000 ] && [ -e $D/flag_bmw27 ]; do sleep 5; done
scene bmw27 .9 26; say "ALL DONE train"
