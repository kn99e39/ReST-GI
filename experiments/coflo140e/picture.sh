#!/bin/bash
# picture.sh SCENE NAME [GENERATOR.pt [ORDERS.npz]]: picture.py on the main checkout through the GPU lock of the owner's PC, memory bounded
O=/c/Projects/ReST-GI/results/coflo140e/pictures; mkdir -p $O; cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb COFLO158_DEVICE=.75 SHIPS_KEPT=C:/Projects/ReST-GI/results/coflo140e/kept PYTHONPATH=C:/Projects/ReST-GI
bash results/coflo150a/gpu.sh -t 170 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo140e/picture.py $1 C:/Projects/ReST-GI/results/coflo140e/pictures/$2.npz $3 $4 > $O/$2.log 2>&1 < /dev/null; echo "exit $?"; grep "light\|Error\|memory" $O/$2.log | cut -c1-220 | tail -8
