#!/bin/bash
# bt.sh TAG d|s A,.. B,.. [n]: the host's work between kernels
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo161a; N=C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt
export COFLO158_GENERATOR=C:/Projects/ReST-GI_wt144/results/coflo140c/spaceship/generator.pt COFLO158_BUDGET=256 COFLO158_PATHS=2
if [ $2 = d ]; then bash results/coflo161a/run/dining.sh -t 60 results/coflo161a/bt_d_$1.log $O/between.py dining none "$3" "$4" ${5:-30}; else bash results/coflo161a/run/ship.sh -t 60 results/coflo161a/bt_s_$1.log $O/between.py ship $N "$3" "$4" ${5:-30}; fi
