#!/bin/bash
# prof.sh TAG: every own kernel of a frame, both scenes, on the worktree's code (experiments/coflo158e/work.py, work_dining.py), by stage
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo161a; E=C:/Projects/ReST-GI_wt161a/experiments/coflo158e; P=external/8dna26/.venv-cu128/Scripts/python.exe
sed "s#C:/Projects/ReST-GI/results/spaceship/opt/work_d.json#$O/work_d_$1.json#" $E/work_dining.py > results/coflo161a/work_dining_$1.py
bash results/coflo161a/run/dining.sh -t 90 results/coflo161a/work_d_$1.log $O/work_dining_$1.py
COFLO158_GENERATOR=C:/Projects/ReST-GI_wt144/results/coflo140c/spaceship/generator.pt COFLO158_BUDGET=256 COFLO158_PATHS=2 bash results/coflo161a/run/ship.sh -t 90 results/coflo161a/work_s_$1.log $E/work.py C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt $O/work_s_$1.json
for n in d s; do echo "== $n"; grep "own kernels\|^frame" results/coflo161a/work_${n}_$1.log | cut -c1-260; $P results/coflo156/by_stage.py results/coflo161a/work_${n}_$1.json 6 | cut -c1-260; done
