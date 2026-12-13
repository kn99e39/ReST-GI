#!/usr/bin/env bash
# WL129 Amendment 1 (execution scheduling only): main phase of chain129.sh with independent stages in three concurrent groups
# (the stages are CPU-bound single-thread Python tracing at ~3 % GPU, ~2.3 GB GPU memory each). Same stages, scripts, arguments
# and outputs as chain129.sh Phase M; each stage is skipped if its output exists; a failed stage stops its group and the chain
# does not run viz / analysis.
set -Eeuo pipefail
w=$HOME/rest_apf129; r=$w/results; cd "$w"
YIELD=/tmp/transgi_yield
touch "$YIELD"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$w/logs/gpu129.csv" &
mon=$!
trap 'rc=$?; kill $mon 2>/dev/null || true; rm -f "$YIELD"; echo "CHAIN_END rc=$rc $(date -u +%FT%TZ)" >> "$w/logs/chain129.state"' EXIT
st() { echo "$1 $(date -u +%FT%TZ)" >> "$w/logs/chain129.state"; }
stage() {   # stage NAME OUTPUT SCRIPT ARGS...
    local name=$1 outp=$2; shift 2
    if [[ -e "$outp" ]]; then st "SKIP $name"; return 0; fi
    st "START $name"
    ./run129.sh "$name" "$@"
    if ! grep -q '^DONE' "$w/logs/$name.status"; then st "FAILED $name"; return 1; fi
    st "DONE $name"
}
CASES="bmw lr3 H1 H2 H3"
st "MAIN_PARALLEL_START"
gE() {
    for c in lr3 H1 H2 H3; do stage "E_$c" "$r/E/E_${c}_T0.json" moduleE129.py "$r/E" "$c" || return 1; done
    stage H "$r/H/H.json.done" moduleH129.py "$r/H" || return 1
    touch "$r/H/H.json.done"
}
gF() {
    stage F_bmw "$r/F/F_bmw.json.done" moduleF129.py "$r/F" || return 1
    touch "$r/F/F_bmw.json.done"
}
gG() {
    for c in lr3 bmw H1 H2 H3; do
        stage "G_$c" "$r/G/G_$c.json.done" moduleG129.py "$r/G" "$c" || return 1
        touch "$r/G/G_$c.json.done"
    done
}
gE & pE=$!
gF & pF=$!
gG & pG=$!
ok=1
wait $pE || ok=0
wait $pF || ok=0
wait $pG || ok=0
if [[ $ok != 1 ]]; then st "MAIN_GROUP_FAILED"; exit 1; fi
for c in $CASES; do stage "viz_$c" "$r/viz/viz_$c.npz" viz129.py "$r" "$c" || exit 1; done
stage analysis "$r/analysis/analysis.json" analyze129.py "$r" || exit 1
st "COMPLETE"
