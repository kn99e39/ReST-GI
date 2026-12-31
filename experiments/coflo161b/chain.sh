#!/bin/bash
# chain.sh NAME..: cut_in.py and orders_in.py for the trial scenes, one after the other; the responses of materials and canopy are those of the scene itself (the same meshes and materials)
cd /c/Projects/ReST-GI; Q=results/coflo162; W=C:/Projects/ReST-GI/$Q
for n in "$@"; do s=${n%%_in*}; [ -f $Q/kept/$n/spaceship_carrier.pt ] || T=100 bash $Q/run.sh cut_$n $W/cut_in.py $n
  cp -n results/spaceship/three/$s/glass_*.pt results/spaceship/three/$s/canopy.pt $Q/kept/$n/; T=200 bash $Q/run.sh orders_$n $W/orders_in.py $n; grep "patches, \|Error\|GB at" $Q/orders_$n.log | cut -c1-300; done
