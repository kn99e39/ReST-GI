#!/bin/bash
# price.sh: detached, LabServer69, when train_repaired.sh is over: worklog 140D: BMW27 at rest with its new weights where memory allows the states of the default (price 4e-5) beside those of the pictures made on 12 GB (4e-4): is the floor's reflection lost by the price?
. $(dirname $0)/env.sh; cd $D; X=$D/repaired; export COFLO140C_KEPT=$D/kept COFLO140C_DEVICE=.9 COFLO140C_REFS=$D/refs PYTHONPATH=$X:$X/experiments/coflo140c:$X/experiments/coflo140; mkdir -p $D/pictures; S=$D/price.status
until grep -q "ALL DONE repaired" train.status; do sleep 3; done
for p in 4e-5 4e-4; do (cd $X/experiments/coflo140c; timeout 600 $PY -u -B bench.py bmw27 $D/pictures/bmw_$p.json --unkept --price $p --pose rest --pictures rest --spp 64 repaired=$D/trained/bmw27/repaired_1/generator.pt > $D/pictures/bmw_$p.log 2>&1); echo "price $p exit $? $(grep -E '^\[.*repaired rest|Error' $D/pictures/bmw_$p.log | tail -1 | cut -c1-220) $(date +%T)" >> $S; done; echo "ALL DONE price" >> $S
