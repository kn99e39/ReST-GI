#!/usr/bin/env bash
# WL116B Amendment 3: remaining Stage 1 steps and the predeclared hold release, as one detached server-side job (no session dependence).
#   bash am3_after.sh <run_root>      (LabServer69: ~/rest_sa116b/repo/results/ecro_sa116b/primary)
# s5early -> early (Stage 1C); the hold (holder pid in ~/rest_sa116b/am3_hold.pid) is released iff the OUTCOME is EARLY_FEASIBILITY_SUPPORTED
# or EARLY_DIAGNOSTIC_INCONCLUSIVE (protocol/sa116b_amendment3.json stage_1.1C_rule.consequences); otherwise nothing is started.
set -u
ROOT="$1"; HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${WL116_PY:-$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python}"
export PYTHONUTF8=1 OMP_NUM_THREADS=8 WL116_RESULTS=ecro_sa116b WL116_TAG=WL116B CUDA_VISIBLE_DEVICES=0
say() { echo "$(date '+%F %T') $*" >> "$ROOT/status.txt"; }
"$PY" -B "$HERE/am3_116b.py" s5early "$ROOT" > "$ROOT/logs/am3_s5early.log" 2>&1 || { say "AM3 s5early FAILED (hold kept)"; exit 1; }
"$PY" -B "$HERE/am3_116b.py" early "$ROOT" > "$ROOT/logs/am3_early.log" 2>&1 || { say "AM3 early FAILED (hold kept)"; exit 1; }
OUT=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['OUTCOME'])" "$ROOT/analysis/am3/early_decision.json")
say "AM3 STAGE 1C $OUT (exploratory)"
case "$OUT" in
  EARLY_FEASIBILITY_SUPPORTED|EARLY_DIAGNOSTIC_INCONCLUSIVE)
    HP=$(cat "$HOME/rest_sa116b/am3_hold.pid")
    kill "$HP" && say "AM3 hold released (holder $HP ended; the chain's probe processes take over the 5 held items)";;
  *) say "AM3 hold kept ($OUT): no construction started";;
esac
