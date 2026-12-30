#!/bin/bash
# cut.sh SCENE [OF]: cut.py on the merged code of the main checkout through the GPU lock
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI
bash results/coflo150a/gpu.sh -t 1500 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/results/spaceship/three/cut.py "$@" > results/spaceship/three/cut_$1.log 2>&1 < /dev/null; echo "exit $?" >> results/spaceship/three/cut_$1.log
