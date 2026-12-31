#!/bin/bash
# ours_run.sh ROOT PLAN SCENE GENERATOR(1|0) [seconds]: ours_run.py with what the scene's own scripts set (results/coflo150a/dining.sh, experiments/coflo162/run.sh), through the lock, memory bounded (30 GB of the host)
R=/c/Projects/ReST-GI; W=C:/Projects/ReST-GI; O=$R/results/coflo150a; B=$W/experiments/external_baselines/benchmark; cd $R || exit 1
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb OURS_GENERATOR=$4
if [ "$3" = dining ]; then export COFLO150_RESPONSES=$W/results/coflo150/responses COFLO153_MODEL=$W/results/coflo141b/dining_nofit_1/generator.pt PYTHONPATH="$W/experiments/coflo152;$W/experiments/coflo150b;$W/experiments/coflo150a;$W/experiments/coflo150;$W"
elif [ "$3" = lr3 ]; then K=$W/results/coflo140d/shelf; export COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$K OURS_LR3_MODEL=$K/generator.pt PYTHONPATH="$W/experiments/coflo140c;$W/experiments/coflo140;$W"
else export THREE_SCENE=$([ "$3" = ship ] && echo original || echo "$3") COFLO158_PATHS=2 COFLO158_BUDGET=256 PYTHONPATH="$W/experiments/coflo162;$W"; [ "$4" = 1 ] && export COFLO158_GENERATOR=$W/results/coflo140e/trained/${THREE_SCENE}_many_1.pt; fi
exec bash $O/gpu.sh -t "${5:-3000}" $W/external/8dna26/.venv-cu128/Scripts/python.exe $W/results/coflo150a/capped.py 30 $B/ours_run.py "$1" "$2" "$3"
