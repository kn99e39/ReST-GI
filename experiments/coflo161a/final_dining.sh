#!/bin/bash
# final_dining.sh time|quality TAG: the Dining Room by default as worklog 154B measured it, on the code of wt161a, with the weights of the merged partition (worklog 141B)
cd /c/Projects/ReST-GI; O=results/coflo161a/final; mkdir -p $O; W=C:/Projects/ReST-GI/$O; S=C:/Projects/ReST-GI_wt161a/experiments/coflo155a
sed 's#results/coflo150/train_1/generator.pt#results/coflo141b/dining_nofit_1/generator.pt#' results/coflo161a/run/dining.sh > results/coflo161a/run/dining_new.sh
if [ $1 = time ]; then bash results/coflo161a/run/dining_new.sh -t 120 $O/dining_time_$2.log $S/default.py time default $W/dining_time_$2.json; tail -4 $O/dining_time_$2.log | cut -c1-300
else bash results/coflo161a/run/dining_new.sh -t 170 $O/dining_quality_$2.log $S/default.py quality default $W/dining_quality_$2.npz $W/dining_quality_$2.json; tail -6 $O/dining_quality_$2.log | cut -c1-400; fi
