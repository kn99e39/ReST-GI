#!/bin/bash
# stage4.sh: this project's renderer in the mended living room, DNR's released model in the Dining Room, denoiser, scores, tables, pictures. Finished runs are kept
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
say() { echo "$(date '+%F %T') == $*"; }
for g in 1 0; do bash ours_run.sh $R/lr3m $R/lr3m/plan_ours.jsonl lr3 $g > /c/Projects/Baseline_Benchmark/ours_lr3_$g.log 2>&1; say "ours, living room, generator $g: exit $?, $(grep -c ' ms' /c/Projects/Baseline_Benchmark/ours_lr3_$g.log) runs"; done
bash dnr_run.sh $R $R/plan_dnr.jsonl > /c/Projects/Baseline_Benchmark/dnr.log 2>&1; say "DNR: exit $?, $(grep -c ' ms' /c/Projects/Baseline_Benchmark/dnr.log) runs"
bash $G -t 1800 $P denoise.py $R dining own dev quality 2>&1 | grep -v Warn; for m in m1 m2; do bash $G -t 1800 $P denoise.py $R dining c1 $m quality film 2>&1 | grep -v Warn; bash $G -t 1800 $P denoise.py $R/lr3m lr3 c1 $m quality film 2>&1 | grep -v Warn; done; bash $G -t 1800 $P denoise.py $R/lr3m lr3 own dev quality 2>&1 | grep -v Warn
say "the card is free"
$P summary.py $R 12; $P summary.py $R/lr3m 12; $P tables.py $R/tables $R $R/lr3m; $P pictures.py $R/tables $R $R/lr3m
say "stage 4 ends"
