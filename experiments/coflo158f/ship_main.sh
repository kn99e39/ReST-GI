#!/bin/bash
# ship_main.sh: the Spaceship in motion (worklog 158E's protocol) without a generator on the code of C:/Projects/ReST-GI
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="C:/Projects/ReST-GI" COFLO158_BUDGET=256 COFLO158_PATHS=2; O=results/coflo158f
bash results/coflo150a/gpu.sh -t 170 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo158/against.py C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt C:/Projects/ReST-GI/$O/ship_main.json > $O/ship_main.log 2>&1 < /dev/null; echo "exit $?" >> $O/ship_main.log; grep "samples:\|Error" $O/ship_main.log | cut -c1-200
