#!/usr/bin/env bash
# WL132 Amendment 4 Phase A (diagnostic): B6 launch matrix, all 7 WL126D Stage D views, one fresh process per launch, interleaved.
#   I   = B6 replay path (regress132_auth126d sequence), no memory cap (as the Stage B run)
#   IF  = I with INT132_TORCH_MEM_FRACTION=0.4 (matched to the WL126D primary run's memory fraction)
#   ID  = I with torch deterministic algorithms (diagnostic control)
#   H   = historical driver render126d.run_view, Throttle fraction 0.4, duty 1.0
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseA/b6
PY=$R/external/8dna26/.venv-cu128/Scripts/python.exe
export D01_LOOP_RECORD=0 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
ST=$O/chain.status; LOG=$O/chain.log
printf 'label\trc\tstart\tend\n' > $O/steps.tsv
go() { local lab=$1; shift; local t0; t0=$(date -Is); echo "RUNNING $lab $t0" > $ST
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; }
P=experiments/ecro_int132/a4/a4_b6_probe.py
echo "$(date -Is) BEGIN phase A B6 (HEAD $(git rev-parse HEAD))" >> $LOG
go H_A1  "$PY" -B $P --mode H --out $O/H_A1
go I_A1  "$PY" -B $P --mode I --out $O/I_A1
INT132_TORCH_MEM_FRACTION=0.4 go IF_A1 "$PY" -B $P --mode I --out $O/IF_A1
go ID_A1 "$PY" -B $P --mode I --out $O/ID_A1 --det
go I_A2  "$PY" -B $P --mode I --out $O/I_A2
go H_A2  "$PY" -B $P --mode H --out $O/H_A2
go I_A3  "$PY" -B $P --mode I --out $O/I_A3
INT132_TORCH_MEM_FRACTION=0.4 go IF_A2 "$PY" -B $P --mode I --out $O/IF_A2
go ID_A2 "$PY" -B $P --mode I --out $O/ID_A2 --det
go I_A4  "$PY" -B $P --mode I --out $O/I_A4
go H_A3  "$PY" -B $P --mode H --out $O/H_A3
echo "DONE $(date -Is)" > $ST; echo "$(date -Is) DONE" >> $LOG
