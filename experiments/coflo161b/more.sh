#!/bin/bash
cd /c/Projects/ReST-GI; W=C:/Projects/ReST-GI/results/coflo162; for n in floor_in5 floor_in1.22 pillars_in5 pillars_in1.22; do T=150 bash results/coflo162/run.sh spp_$n $W/spp.py $n; grep "samples\|Error" results/coflo162/spp_$n.log | cut -c1-200; done
export COFLO152_PATH=C:/Projects/ReST-GI COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
for f in 1 0.7 0.5; do bash results/coflo150a/dining.sh -t 170 C:/Projects/ReST-GI results/coflo162/dining_$f.log C:/Projects/ReST-GI/results/coflo155a/on_path.py $W/dining_sizes.py $f; grep "dining x\|Error" results/coflo162/dining_$f.log | cut -c1-300; done; date
