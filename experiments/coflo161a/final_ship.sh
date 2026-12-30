#!/bin/bash
# final_ship.sh gen|nogen: the Spaceship in motion as worklogs 158C and 158E measured it (against.py, measures.py), on the code of wt161a
cd /c/Projects/ReST-GI; W=C:/Projects/ReST-GI/results/spaceship; O=results/coflo161a/final; mkdir -p $O; export COFLO158_BUDGET=256 COFLO158_PATHS=2
[ $1 = gen ] && export COFLO158_GENERATOR=C:/Projects/ReST-GI_wt144/results/coflo140c/spaceship/generator.pt
bash results/coflo161a/run/ship.sh -t 170 $O/against_$1.log C:/Projects/ReST-GI_wt161a/experiments/coflo158/against.py $W/reconstructor_paths.pt C:/Projects/ReST-GI/$O/against_$1.json; grep -a "samples:\|Error\|exit" $O/against_$1.log | cut -c1-200
PYTHONUTF8=1 external/8dna26/.venv-cu128/Scripts/python.exe C:/Projects/ReST-GI_wt161a/experiments/coflo158/measures.py spaceship C:/Projects/ReST-GI/$O/against_$1.npz C:/Projects/ReST-GI/$O/measures_$1.json < /dev/null | grep "NRC 64\|tracing 64\|ours"
