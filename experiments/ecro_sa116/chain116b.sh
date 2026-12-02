#!/usr/bin/env bash
# WL116B chain (protocol protocol/sa116b.json). Usage: bash chain116b.sh <run_root>   (resumable; no manual gates)
# A1 pilot precision ladder (2,048 -> 4,096 per failing pilot geometry) -> A2 all SELECTION geometries (2,048 -> 4,096 per geometry with an
# unqualified view) -> A3 original WL116 rule + predeclared WL116B outcome mapping -> on D: Stage B (WL116 code; probes at the final level)
# -> Stage C (precision-qualified independent oracle) -> D116 data -> WL116 Stage D-H chains.
set -u
mkdir -p "$1" && ROOT="$(cd "$1" && (pwd -W 2>/dev/null || pwd))"
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1 OMP_NUM_THREADS=4 WL116_RESULTS=ecro_sa116b WL116_CHUNK=2 WL116_CONB=16 WL116_TAG=WL116B
# Amendment 2 (owner-approved 2026-12-02): constructions from scratch started after the amendment (Stage B probes, Stage C conC / probesC)
# use 8 proposals per slot per launch (the WL116A setting; estimator unchanged) and run as two processes (main + worker, lock per
# directory). Extensions (stageA116b extend / extendC, fixed 16) and every completed construction are unchanged.
export WL116_CONB=8
W2() { echo "( $CB worker \"$ROOT\" $1 > \"$ROOT/logs/$2_worker.log\" 2>&1 & ) ;"; }
STATUS="$ROOT/status.txt"; mkdir -p "$ROOT/logs" "$ROOT/analysis" "$ROOT/stageA" "$ROOT/stageB" "$ROOT/stageC" "$ROOT/tests"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
run() { local name=$1; shift; step "$name" "$ROOT/logs/$name.done" bash -c "$* && touch \"$ROOT/logs/$name.done\""; }
A="\"$PY\" -B \"$HERE/stageA116b.py\""; Y="\"$PY\" -B \"$HERE/analyzeA116b.py\""; CB="\"$PY\" -B \"$HERE/stageC116b.py\""
TB="\"$PY\" -B \"$HERE/tests116b.py\""
py() { "$PY" -B "$@" 2> /dev/null | tail -1; }
say "CHAIN116B START commit=$(git -C "$REPO" rev-parse HEAD) host=$(hostname)"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$ROOT/logs/gpu_util.csv" 2>/dev/null; sleep 5; done ) &
GPULOG=$!; trap 'kill $GPULOG 2>/dev/null' EXIT
PILOT_KEYS="F3 F0 SEQ_A_lift_3 SEQ_B_slide_2"
ALL_KEYS="F0 F1 F2 F3 SEQ_A_lift_1 SEQ_A_lift_2 SEQ_A_lift_3 SEQ_B_slide_1 SEQ_B_slide_2 SEQ_C_independent_1 SEQ_C_independent_3"
REST_KEYS=$(for k in $ALL_KEYS; do case " $PILOT_KEYS " in *" $k "*) ;; *) printf '%s ' "$k";; esac; done)
# ---------------- A1: pilot geometries 1,024 -> 2,048 (-> 4,096 for a geometry with an unqualified pilot view)
run extA1_2048    "$A extend \"$ROOT\" 2048 $PILOT_KEYS"
run testsA1_2048  "$TB \"$ROOT\" A 2048"
run streamsA1_2048 "$A streams \"$ROOT\" 2048 $PILOT_KEYS"
run precA1_2048   "$Y precision \"$ROOT\" 2048 a1_n2048 $(py "$HERE/analyzeA116b.py" tags X PILOT $PILOT_KEYS)"
F1=$(py "$HERE/analyzeA116b.py" failing "$ROOT" a1_n2048)
say "A1 n2048 unqualified pilot geometries: [${F1}]"
if [ -n "$F1" ]; then
  run extA1_4096    "$A extend \"$ROOT\" 4096 $F1"
  run testsA1_4096  "$TB \"$ROOT\" A 4096"
  run streamsA1_4096 "$A streams \"$ROOT\" 4096 $F1"
  run precA1_4096   "$Y precision \"$ROOT\" 4096 a1_n4096 $(py "$HERE/analyzeA116b.py" tags X PILOT $F1)"
  F1B=$(py "$HERE/analyzeA116b.py" failing "$ROOT" a1_n4096)
  [ -n "$F1B" ] && { say "STOP A_PRECISION_UNRESOLVED (pilot precision not reached at N = 4,096: $F1B)"; exit 0; }
fi
say "A1 PILOT PRECISION QUALIFIED (4,096: [${F1}])"
# ---------------- A2: remaining geometries 64 -> 2,048; every contact-valid view; 4,096 for geometries with an unqualified view
AT2048=$(for k in $ALL_KEYS; do case " $F1 " in *" $k "*) ;; *) printf '%s ' "$k";; esac; done)
run extA2_2048    "$A extend \"$ROOT\" 2048 $REST_KEYS"
run testsA2_2048  "$TB \"$ROOT\" A 2048"
run streamsA2_2048 "$A streams \"$ROOT\" 2048 $ALL_KEYS"
run precA2_2048   "$Y precision \"$ROOT\" 2048 a2_n2048 $(py "$HERE/analyzeA116b.py" tags X $AT2048)"
[ -n "$F1" ] && run precA2_4096pilot "$Y precision \"$ROOT\" 4096 a2_n4096_pilotgeoms $(py "$HERE/analyzeA116b.py" tags X $F1)"
F2=$(py "$HERE/analyzeA116b.py" failing "$ROOT" a2_n2048)
say "A2 n2048 geometries with an unqualified view: [${F2}]"
if [ -n "$F2" ]; then
  run extA2_4096    "$A extend \"$ROOT\" 4096 $F2"
  run testsA2_4096  "$TB \"$ROOT\" A 4096"
  run streamsA2_4096 "$A streams \"$ROOT\" 4096 $F2"
  run precA2_4096   "$Y precision \"$ROOT\" 4096 a2_n4096 $(py "$HERE/analyzeA116b.py" tags X $F2)"
fi
# ---------------- A3
run finalizeA "$Y finalize \"$ROOT\""
step decideA3 "$ROOT/analysis/stageA3_decision.json" "$PY" -B "$HERE/analyzeA116b.py" decide "$ROOT"
OUT=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['OUTCOME'])" "$ROOT/analysis/stageA3_decision.json")
say "STAGE A3 OUTCOME $OUT"
case "$OUT" in D_*) ;; *) say "STOP $OUT"; exit 0;; esac
# ---------------- Stage B (unchanged WL116 code; probes at the final level of their geometry)
step probesB "$ROOT/stageB/probes.done" bash -c "$(W2 probesB probesB) $CB probesB \"$ROOT\" && touch \"$ROOT/stageB/probes.done\""
bash "$HERE/chainB116.sh" "$ROOT" || fail chainB116
tail -3 "$STATUS" | grep -q "^.\{19\} STOP" && { say "CHAIN116B END (stop condition recorded)"; exit 0; }
grep -q "STAGE B SELECTED" "$STATUS" || fail "no Stage B selection"
# ---------------- Stage C (precision-qualified independent compact oracle)
say "STAGE C START"
step refsC "$ROOT/refs/ref_manifest.json" "$PY" -B "$HERE/stageC116.py" refs "$ROOT"
step denseC "$ROOT/stageC/dense.done" bash -c "\"$PY\" -B \"$HERE/stageC116.py\" dense \"$ROOT\" && touch \"$ROOT/stageC/dense.done\""
run conC_2048      "$(W2 'conC 2048' conC_2048) $CB conC \"$ROOT\" 2048"
run testsC_2048    "$TB \"$ROOT\" C 2048"
run streamsC_2048  "$CB streamsC \"$ROOT\" 2048"
run precC_2048     "$CB precisionC \"$ROOT\" 2048 n2048"
FC=$("$PY" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['failing_keys']))" "$ROOT/analysis/precisionC_n2048.json")
say "C n2048 geometries with an unqualified view: [${FC}]"
if [ -n "$FC" ]; then
  run extC_4096     "$A extendC \"$ROOT\" 4096 $FC"
  run testsC_4096   "$TB \"$ROOT\" C 4096"
  run streamsC_4096 "$CB streamsC \"$ROOT\" 4096 $FC"
  run precC_4096    "$CB precisionC \"$ROOT\" 4096 n4096"
fi
run finalizeC "$CB finalizeC \"$ROOT\""
run probesC   "$(W2 probesC probesC) $CB probesC \"$ROOT\""
touch "$ROOT/stageC/con.done" "$ROOT/stageC/probes.done" "$ROOT/stageC/streams.done"
step analyzeC "$ROOT/analysis/stageC_decision.json" "$PY" -B "$HERE/analyzeC116.py" "$ROOT"
step decideC "$ROOT/analysis/stageC_decision_116b.json" "$PY" -B "$HERE/stageC116b.py" decideC "$ROOT"
VC=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['VERDICT'])" "$ROOT/analysis/stageC_decision_116b.json")
if [ "$VC" != "QUALIFIED" ]; then say "STOP STAGE_C_$VC: $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['original_rules'], d['fraction_qualified'], d['unqualified_FRESH2'])" "$ROOT/analysis/stageC_decision_116b.json")"; exit 0; fi
say "STAGE C QUALIFIED"
# ---------------- D116 data (execution order: after the Stage C admission; data unchanged) -> WL116 Stage D-H
for sp in "val 0 16" "train 0 192"; do set -- $sp
  [ -e "$ROOT/stageD/d116/$1/done_$2_$3" ] && continue
  "$PY" -B "$HERE/data116.py" "$ROOT" $1 $2 $3 >> "$ROOT/logs/data116.log" 2>&1 || fail "D116 data $1"
done
say "D116 data done"
for nxt in chainD116.sh chainE116.sh; do
  bash "$HERE/$nxt" "$ROOT" || fail "$nxt"
  tail -3 "$STATUS" | grep -q "^.\{19\} STOP" && { say "CHAIN116B END (stop condition recorded)"; exit 0; }
done
say "CHAIN116B COMPLETE"
