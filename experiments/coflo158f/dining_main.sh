#!/bin/bash
# dining_main.sh time|quality: the Dining Room by default (worklog 154B's protocol) on the code of C:/Projects/ReST-GI, weights of worklog 141B
cd /c/Projects/ReST-GI; export COFLO152_PATH="C:/Projects/ReST-GI" COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz; W=C:/Projects/ReST-GI/results/coflo158f; S=C:/Projects/ReST-GI/experiments/coflo155a/default.py
if [ $1 = time ]; then a="time default $W/dining_time_main.json"; else a="quality default $W/dining_quality_main.npz $W/dining_quality_main.json"; fi
bash results/coflo150a/dining.sh -t 170 C:/Projects/ReST-GI results/coflo158f/dining_$1_main.log C:/Projects/ReST-GI/results/coflo155a/on_path.py $S $a; grep "spp\|Error" results/coflo158f/dining_$1_main.log | tail -5 | cut -c1-260
