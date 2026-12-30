#!/bin/bash
# pictures_ship.sh VARIANT..: 141B, the Spaceship on the partitions, on LabServer69 (ship_plain.py)
B=$HOME/rest_coflo140/dev/b141; Q=$HOME/rest_coflo140/dev/ship; . $Q/work/env.sh; cd $B; S=$B/status; X=$B/tree; export COFLO158_DEVICE=.7
for v in "$@"; do k=$B/kept/ship_$v; mkdir -p $k; ln -sf $Q/kept/glass_*.pt $k/; COFLO158_KEPT=$k PYTHONPATH=$Q/work_final:$X:$X/experiments/coflo140 timeout 1500 $PY -u -B with_carrier.py carriers/ship_$v.pt $B/ship_plain.py out/ship_$v.npz > out/ship_$v.log 2>&1; echo "pictures ship $v exit $? $(date +%T)" >> $S; done
