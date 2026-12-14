#!/usr/bin/env bash
# WL132 Amendment 4 Phase A (diagnostic): V2 GPU diagnostics on the design items only (train g000-g007), new stack.
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseA/v2
PY=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
ST=$O/chain.status; LOG=$O/chain.log
printf 'label\trc\tstart\tend\n' > $O/steps.tsv
go() { local lab=$1; shift; local t0; t0=$(date -Is); echo "RUNNING $lab $t0" > $ST
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; }
D=results/ecro_lr3_114a/primary/data/train
echo "$(date -Is) BEGIN phase A V2 (HEAD $(git rev-parse HEAD))" >> $LOG
go native_design "$PY" -B experiments/ecro_int132/a4/a4_v2.py native --items $D/g000.npz $D/g001.npz $D/g002.npz $D/g003.npz $D/g004.npz $D/g005.npz $D/g006.npz $D/g007.npz --m 4 --offset 9000000 --out $O/native_design_g000_g007.json
go selfstat "$PY" -B experiments/ecro_int132/a4/a4_v2.py selfstat --reps 4 --oracle-spp 256 --offset 20000000 --out $O/selfstat_g000_l0.json
echo "DONE $(date -Is)" > $ST; echo "$(date -Is) DONE" >> $LOG
