#!/bin/bash
# teach.sh SCENE: the Reconstructor of one of the three scenes: 500 views of its renderer with its generator (on D:, 26 GB a scene), 40,000 steps, as worklog 158C made that of the Spaceship. In pieces of two minutes, the lock free between them
cd /c/Projects/ReST-GI; s=$1; O=results/coflo162/three; V=/d/ReST-GI_views/coflo162_$s; W=D:/ReST-GI_views/coflo162_$s; mkdir -p $V $O; export COFLO158_SECONDS=100 COFLO155_SECONDS=120
say() { echo "$(date '+%F %T') $s $*" >> $O/teach.status; }
[ -f $O/$s.generator ] || { say "no generator"; exit 1; }
for k in $(seq 1 14); do [ -f $V/0499/clean.npy ] && break; bash experiments/coflo162/run.sh $s views_${s}_$k 200 views.py $W 0 500; say "views $(ls $V | wc -l) $(tail -n 1 $O/views_${s}_$k.log)"; done
[ -f $V/0499/clean.npy ] || { say "views missing"; exit 1; }
for k in $(seq 1 24); do [ -f $O/reconstructor_$s.pt ] && break; bash experiments/coflo162/run.sh $s train_${s}_$k 200 ../coflo158/train.py $W C:/Projects/ReST-GI/$O/reconstructor_$s.pt full 40000; say "train $(grep -a step $O/train_${s}_$k.log | tail -n 1) $(tail -n 1 $O/train_${s}_$k.log)"; done
grep -a "held-out" $O/train_${s}_*.log | tail -n 3 >> $O/teach.status; say DONE
