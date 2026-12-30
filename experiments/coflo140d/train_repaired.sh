#!/bin/bash
# train_repaired.sh: detached, LabServer69: worklog 140D: BMW27 and then LR3 on the form factors of the repaired exposure (worklog 158F, 5ffea39f) and with links whose short segments do not stop the launch (fixed.py), in the tree ``repaired``.
. $(dirname $0)/env.sh; cd $D; S=$D/train.status; say() { echo "$* $(date +%T)" >> $S; }; say "START repaired pid $$"; X=$D/repaired; export COFLO140C_KEPT=$D/kept COFLO140C_DEVICE=.9; new="env PYTHONPATH=$X:$X/experiments/coflo140d"; E=$X/experiments/coflo140d
scene() { s=$1; host=$2; before=$3
  (cd $E; timeout 600 $new $PY -u -B inputs.py $s $D/out/inputs_${s}_repaired.pt > $D/out/inputs_${s}_repaired.log 2>&1); c=$?; say "inputs $s, repaired code, exit $c"; [ $c = 0 ] || return 1
  [ -n "$before" ] && { (cd $E; $PY -B inputs.py --compare $before $D/out/inputs_${s}_repaired.pt > $D/out/inputs_${s}_repair.txt 2>&1); say "inputs $s against $(basename $before): $(tail -n 1 $D/out/inputs_${s}_repair.txt | cut -c1-200)"; }
  [ -e $D/trained/$s/present_1/generator.pt ] && { (cd $E; timeout 600 $new $PY -u -B held.py $s $D/light/$s $D/trained/$s/present_1/generator.pt > $D/out/held_${s}_repaired.txt 2>&1); say "held $s, weights of before on the repaired inputs: $(tail -n 1 $D/out/held_${s}_repaired.txt | cut -c1-200)"; }
  (cd $E; timeout 1200 $new $PY -u -B train.py $s $D/light/$s $D/trained/$s/smoke_repaired --set many --count 1500 --seed 9 --with steps=24 check_every=12 held=2 warmup=4 > $D/out/smoke_${s}_repaired.log 2>&1); c=$?; say "smoke $s exit $c"; [ $c = 0 ] || return 1
  for try in 1 2 3; do (cd $E; timeout 14000 $new $PY -u -B train.py $s $D/light/$s $D/trained/$s/repaired_1 --set many --count 1500 --seed 1 --host-gb $host >> $D/out/repaired_$s.log 2>&1); c=$?; say "train $s repaired try $try exit $c"; [ $c = 0 ] && break; sleep 10; done
  sha256sum $D/trained/$s/repaired_1/generator.pt >> $S; }
scene bmw27 26 ""; scene lr3 26 $D/out/inputs_lr3_new.pt; say "ALL DONE repaired"
