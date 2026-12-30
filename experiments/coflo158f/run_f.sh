#!/bin/bash
# run_f.sh LOG args: one.py on the code of wt158f
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI_wt158f COFLO158_PATHS=2 TAG=fixed_; L=results/spaceship/three/foot/$1.log; shift
bash results/coflo150a/gpu.sh -t 60 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/results/spaceship/three/foot/one.py "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L; grep "Error\|rror:" $L | cut -c1-300
