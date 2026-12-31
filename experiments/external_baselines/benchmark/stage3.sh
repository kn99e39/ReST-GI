#!/bin/bash
# stage3.sh: the living room again with its shelf off the wall, this project's renderer in the other four scenes, path tracing timed again without writing images, denoiser, scores, tables. Finished runs are kept
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
say() { echo "$(date '+%F %T') == $*"; }
say "ours"; for s in dining ship pillars floor; do for g in 1 0; do bash ours_run.sh $R $R/plan_ours.jsonl $s $g > /c/Projects/Baseline_Benchmark/ours_${s}_$g.log 2>&1; say "ours, $s, generator $g: exit $?, $(grep -c ' ms' /c/Projects/Baseline_Benchmark/ours_${s}_$g.log) runs"; done; done
say "living room: references"; bash $G -t 1800 $P reference.py $R/lr3m lr3 own dev 4096 0 4 8 12 16 20 24 28 32 36 40 44 2>&1 | grep -v Warn; bash main_lr3.sh references guides
say "living room: Falcor"; bash restir_stage.sh main lr3
say "living room: path tracing and NRC"; bash main_lr3.sh quality film time denoise
say "path tracing timed again"; $P bench.py $R/plan_main.jsonl time; $P bench.py $R/plan_restir_main.jsonl time
say "denoiser"; for s in dining ship pillars floor; do bash $G -t 1800 $P denoise.py $R $s own dev quality 2>&1 | grep -v Warn; for m in m1 m2; do bash $G -t 1800 $P denoise.py $R $s c1 $m quality film 2>&1 | grep -v Warn; done; done
say "the card is free"
$P summary.py $R 12; $P summary.py $R/lr3m 12; $P tables.py $R/tables $R $R/lr3m; $P pictures.py $R/tables $R $R/lr3m
say "stage 3 ends"
