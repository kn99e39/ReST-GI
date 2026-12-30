#!/bin/bash
# default141b.sh ROOT NAME quality|time: 141B: the Dining Room as the renderer draws it by default (experiments/coflo155a/default.py) on the code in ROOT, through the GPU lock of this PC
R=$1; n=$2; w=$3; O=C:/Projects/ReST-GI_wt144/results/position_free/default141b; cd /c/Projects/ReST-GI
export COFLO152_PATH="$R" COFLO153_MODEL=${4:-C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt} COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
if [ $w = quality ]; then set -- quality default $O/quality_$n.npz $O/quality_$n.json; else set -- time default $O/time_$n.json; fi
bash results/coflo150a/dining.sh -t 170 $R /c/Projects/ReST-GI_wt144/results/position_free/default141b/${w}_$n.log C:/Projects/ReST-GI/results/coflo155a/on_path.py $R/experiments/coflo155a/default.py "$@"
tail -n 8 /c/Projects/ReST-GI_wt144/results/position_free/default141b/${w}_$n.log | cut -c1-260
