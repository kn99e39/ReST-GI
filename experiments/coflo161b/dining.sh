#!/bin/bash
# dining.sh FACTOR [surfaces.json]
cd /c/Projects/ReST-GI; W=C:/Projects/ReST-GI/results/coflo162; export COFLO152_PATH=C:/Projects/ReST-GI COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz; L=results/coflo162/dining_$1${2:+_some}.log
bash results/coflo150a/dining.sh -t 170 C:/Projects/ReST-GI $L C:/Projects/ReST-GI/results/coflo155a/on_path.py $W/dining_sizes.py "$@"; grep "dining x\|Error" $L | cut -c1-330
