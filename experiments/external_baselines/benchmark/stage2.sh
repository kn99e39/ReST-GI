#!/bin/bash
# stage2.sh: the sealed runs after the amendments: references of the living room, ReSTIR PT Enhanced everywhere, TransGI with its direct light drawn by the filter, path tracing timed again, path tracing and NRC in the living room, denoiser, scores, tables. Finished runs are kept
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
say() { echo "$(date '+%F %T') == $*"; }
say "references of the living room"; bash main_lr3.sh references guides
say "Falcor"; bash restir_stage.sh main
say "TransGI again"; $P bench.py $R/plan_restir_main.jsonl quality film; say "times"; $P bench.py $R/plan_restir_main.jsonl time
say "path tracing and NRC in the living room"; bash main_lr3.sh quality film time denoise
say "denoiser"; for s in dining ship pillars floor; do bash $G -t 1800 $P denoise.py $R $s own dev quality 2>&1 | grep -v Warn; for m in m1 m2; do bash $G -t 1800 $P denoise.py $R $s c1 $m quality film 2>&1 | grep -v Warn; done; done
say "the card is free"
$P summary.py $R 12; $P summary.py $R/lr3 12; $P tables.py $R/tables $R $R/lr3; $P pictures.py $R/tables $R $R/lr3
say "stage 2 ends"
