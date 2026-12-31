#!/bin/bash
# stage4b.sh: this project's renderer in the mended living room again, the vase exactly where it stands (protocol, amendment 8); denoiser, scores, tables, pictures. The first runs are kept in runs/vase_moved. Finished runs are kept
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=C:/Projects/Baseline_Benchmark; L=/c/Projects/Baseline_Benchmark/lr3m/runs; export PYTHONUTF8=1; cd "$(dirname "$0")" || exit 1
say() { echo "$(date '+%F %T') == $*"; }
if [ ! -d $L/vase_moved ]; then for d in quality film time; do for c in $L/$d/lr3_*; do mkdir -p $L/vase_moved/$d/$(basename $c); mv $c/ours* $L/vase_moved/$d/$(basename $c)/ 2>/dev/null; done; done; cp $R/lr3m/{scores,times,stay,flicker}.json $L/vase_moved/
  $P -c "import json; from pathlib import Path; p = Path('$R/lr3m/scores.json'); d = json.loads(p.read_text()); k = {q: v for q, v in d.items() if '/ours' not in q}; p.write_text(json.dumps(k)); print(len(d) - len(k), 'scores of ours taken out of', len(d))"; fi          # (summary.py keeps what it finds)
for g in 1 0; do bash ours_run.sh $R/lr3m $R/lr3m/plan_ours.jsonl lr3 $g > /c/Projects/Baseline_Benchmark/ours_lr3b_$g.log 2>&1; say "ours, living room, generator $g: exit $?, $(grep -c ' ms' /c/Projects/Baseline_Benchmark/ours_lr3b_$g.log) runs, not alone: $(grep -c 'NOT ALONE' /c/Projects/Baseline_Benchmark/ours_lr3b_$g.log)"; done
for m in m1 m2; do bash $G -t 1800 $P denoise.py $R/lr3m lr3 c1 $m quality film 2>&1 | grep -v Warn; done; bash $G -t 1800 $P denoise.py $R/lr3m lr3 own dev quality 2>&1 | grep -v Warn
say "the card is free"
$P summary.py $R/lr3m 12; $P tables.py $R/tables $R $R/lr3m; $P pictures.py $R/tables $R $R/lr3m
say "stage 4b ends"
