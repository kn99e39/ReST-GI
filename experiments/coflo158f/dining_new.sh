#!/bin/bash
# dining_new.sh time|quality: the Dining Room by default (worklog 154B's protocol) on the code of C:/Projects/ReST-GI_wt158f, weights of worklog 141B
cd /c/Projects/ReST-GI; export COFLO152_PATH="C:/Projects/ReST-GI_wt158f" COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz; W=C:/Projects/ReST-GI/results/coflo158f; S=C:/Projects/ReST-GI_wt158f/experiments/coflo155a/default.py
if [ $1 = time ]; then a="time default $W/dining_time_new.json"; else a="quality default $W/dining_quality_new.npz $W/dining_quality_new.json"; fi
bash results/coflo150a/dining.sh -t 170 C:/Projects/ReST-GI_wt158f results/coflo158f/dining_$1_new.log C:/Projects/ReST-GI/results/coflo155a/on_path.py $S $a; grep "spp\|Error" results/coflo158f/dining_$1_new.log | tail -5 | cut -c1-260
