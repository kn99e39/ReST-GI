#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder on LR3 as the benchmark of worklog 163 has it (the shelf a millimetre before the wall), through the GPU lock, with a bound on the process's memory
cd /c/Projects/ReST-GI; O=results/coflo166; mkdir -p $O; K=C:/Projects/ReST-GI/results/coflo140d/shelf
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$K; L=$O/$1.log; T=$2; shift 2
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo166/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
