#!/usr/bin/env bash
# WL132 Amendment 4 Phase B (prospective confirmation under experiments/ecro_int132/protocol/amendment4_132.json).
# Refuses to run unless the frozen A4 files are committed and unmodified. Fresh evidence only:
#   B6: 12 fresh launches (H x4, I x4, HD x2, ID x2), all 7 WL126D Stage D views, interleaved, one process per launch.
#   V2: recovered statistic on the confirmation sidecars (train g008-g127 + val g000-g015), bias 0 and the 0.01 sensitivity
#       control (CPU, run beside the B6 launches), native control on the same items (GPU, m 4, offset 41,000,000).
# Then a4_b6_analyze.py and a4_verdict132.py. Local RTX 5080; waits until the GPU is free of other jobs.
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseB
mkdir -p $O/b6 $O/v2
ST=$O/chain.status; LOG=$O/chain.log
LEG=$R/external/8dna26/.venv-cu128/Scripts/python.exe
NEW=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe
SYS=python
export D01_LOOP_RECORD=0 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
A4=experiments/ecro_int132/a4
FROZEN="experiments/ecro_int132/protocol/amendment4_132.json $A4/a4_b6_probe.py $A4/a4_b6_analyze.py $A4/a4_v2.py $A4/a4_verdict132.py $A4/chain_a4_phaseB.sh"
if ! git diff --quiet HEAD -- $FROZEN || [ -n "$(git status --porcelain -- $FROZEN)" ]; then
  echo "REFUSED_UNCOMMITTED $(date -Is)" > $ST; echo "$(date -Is) refused: frozen A4 files not committed / modified" >> $LOG; exit 3; fi
if [ ! -e results/fs125b/primary/render/er/1/E2_T0_0.npz ] || [ ! -e results/fsr124/primary/physical_e3_0.npz ]; then
  echo "REFUSED_INPUTS $(date -Is)" > $ST; echo "$(date -Is) refused: WL125 inputs of render126d missing" >> $LOG; exit 4; fi
echo "$(date -Is) BEGIN phase B (HEAD $(git rev-parse HEAD); amendment4_132.json LF sha256 $(tr -d '\r' < experiments/ecro_int132/protocol/amendment4_132.json | sha256sum | cut -c1-64))" >> $LOG
[ -f $O/steps.tsv ] || printf 'label\trc\tstart\tend\n' > $O/steps.tsv
go() { local lab=$1; shift; local t0; t0=$(date -Is); echo "RUNNING $lab $t0" > $ST
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; return $rc; }

gocpu() { local lab=$1; shift; local t0; t0=$(date -Is)      # as go, without touching the status file (runs beside the GPU steps)
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; return $rc; }

# V2 CPU part beside the B6 launches
SC=$(ls results/int132/primary/lr3_sidecar/train/g*_pt132.npz | awk -F/ '{n=substr($NF,2,3)+0; if (n>=8) print}')
SCV=$(ls results/int132/primary/lr3_sidecar/val/g*_pt132.npz)
nsc=$(echo $SC $SCV | wc -w); echo "$(date -Is) V2 confirmation sidecars: $nsc" >> $LOG
( gocpu v2_ztest "$SYS" -B $A4/a4_v2.py ztest --sidecars $SC $SCV --out $O/v2/ztest_confirm.json
  gocpu v2_ztest_inj "$SYS" -B $A4/a4_v2.py ztest --bias 0.01 --sidecars $SC $SCV --out $O/v2/ztest_confirm_bias0p01.json ) &
CPU_PID=$!

echo "WAITING_GPU $(date -Is)" > $ST
while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${m:-99999}" -lt 2500 ] && break; sleep 60; done
echo "$(date -Is) GPU free (${m} MiB used)" >> $LOG
P=$A4/a4_b6_probe.py
B=$O/b6
go H_B1  "$LEG" -B $P --mode H --out $B/H_B1
go I_B1  "$LEG" -B $P --mode I --out $B/I_B1
go HD_B1 "$LEG" -B $P --mode H --det --out $B/HD_B1
go ID_B1 "$LEG" -B $P --mode I --det --out $B/ID_B1
go I_B2  "$LEG" -B $P --mode I --out $B/I_B2
go H_B2  "$LEG" -B $P --mode H --out $B/H_B2
go I_B3  "$LEG" -B $P --mode I --out $B/I_B3
go H_B3  "$LEG" -B $P --mode H --out $B/H_B3
go HD_B2 "$LEG" -B $P --mode H --det --out $B/HD_B2
go ID_B2 "$LEG" -B $P --mode I --det --out $B/ID_B2
go I_B4  "$LEG" -B $P --mode I --out $B/I_B4
go H_B4  "$LEG" -B $P --mode H --out $B/H_B4

IT=$(for f in $SC $SCV; do s=$(basename $f _pt132.npz); echo results/ecro_lr3_114a/primary/data/$(basename $(dirname $f))/$s.npz; done)
go v2_native "$NEW" -B $A4/a4_v2.py native --items $IT --m 4 --offset 41000000 --out $O/v2/native_confirm.json
wait $CPU_PID
go b6_analyze "$SYS" -B $A4/a4_b6_analyze.py --launches $B/H_B1 $B/H_B2 $B/H_B3 $B/H_B4 $B/I_B1 $B/I_B2 $B/I_B3 $B/I_B4 $B/HD_B1 $B/HD_B2 $B/ID_B1 $B/ID_B2 --out $O/b6/analysis_phaseB.json
go verdict "$SYS" -B $A4/a4_verdict132.py --b6 $O/b6/analysis_phaseB.json --v2-sc $O/v2/ztest_confirm.json --v2-inj $O/v2/ztest_confirm_bias0p01.json --v2-nat $O/v2/native_confirm.json --out $O/verdict_a4.json
echo "DONE $(date -Is)" > $ST; echo "$(date -Is) DONE" >> $LOG
