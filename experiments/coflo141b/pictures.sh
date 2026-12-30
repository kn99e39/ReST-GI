#!/bin/bash
# pictures.sh: 141B, pictures of LR3, BMW27 and the Dining Room on the partitions of recut.sh, on LabServer69: every order by repeated coupling (no generator, so nothing is trained for a partition), and no learned light
B=$HOME/rest_coflo140/dev/b141; X=$B/tree; F=$HOME/rest_coflo140/dev/free; . $F/env.sh; cd $B; S=$B/status; until grep -q "ALL DONE recut" $S; do sleep 3; done
export PYTHONPATH=$X:$X/experiments/coflo140c:$X/experiments/coflo140 COFLO140C_DEVICE=.9 COFLO140C_REFS=$B/refs COFLO140C_KEPT=$F/kept; mkdir -p out kept
one() { s=$1; v=$2; shift 2; k=$B/kept/${s}_$v; mkdir -p $k/$s; ln -sfn $F/kept/$s/responses $k/$s/responses; COFLO140C_KEPT=$k timeout 900 $PY -u -B with_carrier.py carriers/${s}_$v.pt $X/experiments/coflo140c/bench.py $s out/${s}_$v.json "$@" > out/${s}_$v.log 2>&1; echo "pictures $s $v exit $? $(date +%T)" >> $S; }
for v in now piece both; do one lr3 $v --pictures "rest;sofa 40 cm;table 50 cm;table turned 30 degrees" --spp 64 exact=exact nothing=nothing; done
for v in now piece both; do one bmw27 $v --price 4e-4 --pictures "rest" --spp 64 exact=exact nothing=nothing; done
echo "ALL DONE pictures $(date +%T)" >> $S
