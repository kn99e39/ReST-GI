#!/bin/bash
# after.sh: after main.sh, on the development motion: the settings of ReSTIR PT Enhanced for the four scenes, and of NRC and ReSTIR PT Enhanced for the living room; the check of the living room's drawn camera
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
$P bench.py $R/plan_restir_choose.jsonl; $P choose_restir.py
export BENCH_ROOT=$R/lr3
$P bench.py $R/lr3/plan_choose.jsonl; $P choose.py; $P bench.py $R/lr3/plan_restir_choose.jsonl; $P choose_restir.py
echo "$(date '+%F %T') settings chosen"
