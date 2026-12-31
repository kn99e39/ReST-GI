#!/bin/bash
# after.sh: once Falcor's runs of the choice are done (restir_stage.sh choose): the settings of NRC for the living room, the check of its drawn camera, and the settings of ReSTIR PT Enhanced everywhere
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
until grep -q "stage choose ends" /c/Projects/Baseline_Benchmark/restir_choose.log; do sleep 3; done
$P choose_restir.py
export BENCH_ROOT=$R/lr3
$P bench.py $R/lr3/plan_choose.jsonl; $P choose.py; $P choose_restir.py
echo "$(date '+%F %T') settings chosen"
