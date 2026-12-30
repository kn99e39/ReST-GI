#!/bin/bash
# ship_new.sh: the Spaceship in motion (worklog 158E's protocol) without a generator on the code of C:/Projects/ReST-GI_wt158f
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="C:/Projects/ReST-GI_wt158f" COFLO158_BUDGET=256 COFLO158_PATHS=2; O=results/coflo158f
bash results/coflo150a/gpu.sh -t 170 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI_wt158f/experiments/coflo158/against.py C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt C:/Projects/ReST-GI/$O/ship_new.json > $O/ship_new.log 2>&1 < /dev/null; echo "exit $?" >> $O/ship_new.log; grep "samples:\|Error" $O/ship_new.log | cut -c1-200
