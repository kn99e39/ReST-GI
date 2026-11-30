#!/usr/bin/env bash
# WL116A chain (protocol protocol/sa116a.json). Usage: bash chain116a.sh <run_root>   (resumable; no manual gates)
# A1 pilot precision ladder (N = 256, then 1,024 if needed) -> A2 full SELECTION construction at N* -> A3 original WL116 decision ->
# if JOINT_AND_FORM_ADEQUATE: the unchanged WL116 Stage B-H chains on the WL116A root with WL116_NJ = N*.
set -u
mkdir -p "$1" && ROOT="$(cd "$1" && (pwd -W 2>/dev/null || pwd))"
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${WL116_PY:-$REPO/external/8dna26/.venv-cu128/Scripts/python.exe}"
export PYTHONUTF8=1 OMP_NUM_THREADS=4 WL116_RESULTS=ecro_sa116a WL116_CHUNK=2 WL116_CONB=8 WL116_TAG=WL116A
STATUS="$ROOT/status.txt"; mkdir -p "$ROOT/logs" "$ROOT/analysis"
say() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
step() { local name=$1 marker=$2; shift 2; [ -e "$marker" ] && return 0
  "$@" > "$ROOT/logs/$name.log" 2>&1 || fail "$name"; say "$name done: $(tail -1 "$ROOT/logs/$name.log" | cut -c1-300)"; }
say "CHAIN116A START commit=$(git -C "$REPO" rev-parse HEAD)"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$ROOT/logs/gpu_util.csv" 2>/dev/null; sleep 5; done ) &
GPULOG=$!; trap 'kill $GPULOG 2>/dev/null' EXIT
PILOT_KEYS="F3 F0 SEQ_A_lift_3 SEQ_B_slide_2"; PILOT_TAGS="F3_W0 F0_V0 SEQ_A_lift_3_V0 SEQ_B_slide_2_V0"
qualified() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['PRECISION_QUALIFIED'] else 3)" "$ROOT/analysis/precision_n$1.json"; }
# ---------------- A1 pilot ladder
NSTAR=""
for N in 256 1024; do
  step "extend_pilot_n$N" "$ROOT/stageA/pilot_n$N.done" bash -c "\"$PY\" -B \"$HERE/stageA116a.py\" extend \"$ROOT\" $N $PILOT_KEYS && touch \"$ROOT/stageA/pilot_n$N.done\""
  step "tests_pilot_n$N" "$ROOT/tests/tests116a_n$N.json" "$PY" -B "$HERE/tests116a.py" "$ROOT" $N
  step "streams_pilot_n$N" "$ROOT/stageA/pilot_streams_n$N.done" bash -c "\"$PY\" -B \"$HERE/stageA116a.py\" streams \"$ROOT\" $N $PILOT_TAGS && touch \"$ROOT/stageA/pilot_streams_n$N.done\""
  step "precision_n$N" "$ROOT/analysis/precision_n$N.json" "$PY" -B "$HERE/analyzeA116a.py" precision "$ROOT" $N
  if qualified $N; then NSTAR=$N; break; fi
done
[ -z "$NSTAR" ] && { say "STOP A_PRECISION_UNRESOLVED (pilot precision not reached at N = 1,024)"; exit 0; }
say "A1 BUDGET N*=$NSTAR"
# ---------------- A2 / A3
step "extend_all_n$NSTAR" "$ROOT/stageA/all_n$NSTAR.done" bash -c "\"$PY\" -B \"$HERE/stageA116a.py\" extend \"$ROOT\" $NSTAR && touch \"$ROOT/stageA/all_n$NSTAR.done\""
step "tests_all_n$NSTAR" "$ROOT/tests/tests116a_all_n$NSTAR.done" bash -c "\"$PY\" -B \"$HERE/tests116a.py\" \"$ROOT\" $NSTAR && touch \"$ROOT/tests/tests116a_all_n$NSTAR.done\""
step "streams_all_n$NSTAR" "$ROOT/stageA/all_streams_n$NSTAR.done" bash -c "\"$PY\" -B \"$HERE/stageA116a.py\" streams \"$ROOT\" $NSTAR && touch \"$ROOT/stageA/all_streams_n$NSTAR.done\""
step "decideA3" "$ROOT/analysis/stageA3_decision.json" "$PY" -B "$HERE/analyzeA116a.py" decide "$ROOT" $NSTAR
OUT=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['OUTCOME'])" "$ROOT/analysis/stageA3_decision.json")
say "STAGE A3 OUTCOME $OUT"
case "$OUT" in D_*) ;; *) say "STOP $OUT"; exit 0;; esac
# ---------------- continuation: WL116 Stage B-H chains on the WL116A root
export WL116_NJ=$NSTAR
mklink_dir() {  # Windows junction (Git Bash) or POSIX symlink (Linux server); execution only
  if command -v cygpath > /dev/null 2>&1; then cmd //c mklink //J "$(cygpath -w "$1")" "$(cygpath -w "$2")" > /dev/null; else ln -s "$2" "$1"; fi; }
for pair in "conJ:conJ_n$NSTAR" "streams:streams_n$NSTAR"; do
  link="$ROOT/stageA/${pair%%:*}"; tgt="$ROOT/stageA/${pair##*:}"
  [ -e "$link" ] || mklink_dir "$link" "$tgt" || fail "junction $link"
done
[ -e "$ROOT/stageA/capture" ] || mklink_dir "$ROOT/stageA/capture" "$REPO/results/ecro_sa116/primary/stageA/capture" || fail "junction capture"
"$PY" - "$ROOT/analysis/stageA3_decision.json" "$ROOT/analysis/stageA_decision.json" <<'EOF' || fail "stageA_decision bridge"
import json, sys
d = json.load(open(sys.argv[1]))
json.dump({'PROCEED': d['PROCEED'], 'JOINT_ADEQUATE': d['JOINT_ADEQUATE'], 'FORM_ADEQUATE': d['FORM_ADEQUATE'], 'mechanism_if_not_adequate': d['OUTCOME'],
           'need_all_pass': d['need_all_pass'], 'summary': d['summary'], 'source': 'WL116A stageA3_decision.json (N* = %d)' % d['N']}, open(sys.argv[2], 'w'), indent=1)
EOF
for nxt in chainB116.sh chainC116.sh chainD116.sh chainE116.sh; do
  bash "$HERE/$nxt" "$ROOT" || fail "$nxt"
  tail -3 "$STATUS" | grep -q "^.\{19\} STOP" && { say "CHAIN116A END (stop condition recorded)"; exit 0; }
done
say "CHAIN116A COMPLETE"
