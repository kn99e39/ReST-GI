#!/bin/bash
# run_bmw.sh LOG SECONDS SCRIPT args: a script of this folder on BMW27 as worklog 140D has it (carrier and responses of results/coflo140d/kept), through the GPU lock, with a bound on the process's memory
cd /c/Projects/ReST-GI; O=results/coflo167; mkdir -p $O
export SUB_SCENE=bmw27 PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO140_BMW27=C:/Projects/ReST-GI/results/coflo140a/from69/scenes_bmw27/scene_bmw27_noglass.xml COFLO140C_KEPT=C:/Projects/ReST-GI/results/coflo140d/kept COFLO140C_DEVICE=.85; L=$O/$1.log; T=$2; shift 2
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo167/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
