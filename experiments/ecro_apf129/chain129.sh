#!/usr/bin/env bash
# WL129 detached execution chain on LabServer69 (frozen protocol apf129_v1).
# Phase P (probe): carriers -> contracts -> Module E on bmw; then waits for logs/release_main (created after the probe review).
# Phase M (main): Module E (lr3, H1-H3) -> Module F (bmw) -> Module G -> Module H -> visualisation -> analysis.
# Every stage is skipped if its output exists (resume); a FAILED stage stops the chain.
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
    if ! grep -q '^DONE' "$w/logs/$name.status"; then st "FAILED $name"; exit 1; fi
    st "DONE $name"
}
CASES="bmw lr3 H1 H2 H3"
stage carriers "$r/carriers/carriers.json" stage_carriers129.py "$r" $CASES
for c in $CASES; do stage "contracts_$c" "$r/contracts/contracts_$c.json" contracts129.py "$r/contracts" "$c"; done
stage E_bmw "$r/E/E_bmw_T0.json" moduleE129.py "$r/E" bmw
st "PROBE_DONE"
rm -f "$YIELD"
while [[ ! -f "$w/logs/release_main" ]]; do sleep 20; done
touch "$YIELD"
st "RELEASED"
for c in lr3 H1 H2 H3; do stage "E_$c" "$r/E/E_${c}_T0.json" moduleE129.py "$r/E" "$c"; done
stage F_bmw "$r/F/F_bmw.json.done" moduleF129.py "$r/F"
touch "$r/F/F_bmw.json.done"
for c in H1 H2 H3 lr3 bmw; do stage "G_$c" "$r/G/G_$c.json.done" moduleG129.py "$r/G" "$c"; touch "$r/G/G_$c.json.done"; done
stage H "$r/H/H.json.done" moduleH129.py "$r/H"
touch "$r/H/H.json.done"
for c in $CASES; do stage "viz_$c" "$r/viz/viz_$c.npz" viz129.py "$r" "$c"; done
stage analysis "$r/analysis/analysis.json" analyze129.py "$r"
st "COMPLETE"
