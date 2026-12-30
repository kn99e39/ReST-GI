#!/bin/bash
# fine_all.sh: original and pillars with floor and backdrop in patches of 2.5 m, and the floor scene so on the repaired code: carriers (cut_fine.py), images (orders_fine.py on the code of wt158f)
cd /c/Projects/ReST-GI; O=results/spaceship/three; W=C:/Projects/ReST-GI/$O; mkdir -p $O/original_fine2 $O/pillars_fine2
for s in original pillars; do T=200 bash $O/run.sh cut_${s}_fine2 $W/cut_fine.py $s 2; tail -3 $O/cut_${s}_fine2.log | cut -c1-120; cp -n $O/$s/glass_*.pt $O/${s}_fine2/; done
bash $O/foot/orders_f.sh original_fine2 pillars_fine2 floor_fine2
