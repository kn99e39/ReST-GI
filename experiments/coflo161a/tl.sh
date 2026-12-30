#!/bin/bash
# tl.sh TAG: timelines of both scenes (what the device waits for), and with BETWEEN="a > b" lists the host's work there
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo161a; N=C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt
export COFLO158_GENERATOR=C:/Projects/ReST-GI_wt144/results/coflo140c/spaceship/generator.pt COFLO158_BUDGET=256 COFLO158_PATHS=2
bash results/coflo161a/run/dining.sh -t 60 results/coflo161a/tl_d_$1.log $O/timeline.py dining none
bash results/coflo161a/run/ship.sh -t 60 results/coflo161a/tl_s_$1.log $O/timeline.py ship $N
for n in d s; do echo "== $n"; grep -v "^\[" results/coflo161a/tl_${n}_$1.log | head -${2:-22} | cut -c1-110; done
