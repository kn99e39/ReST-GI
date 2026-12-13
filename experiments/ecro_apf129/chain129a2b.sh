#!/usr/bin/env bash
# WL129 Amendment 2 continuation: a2_gate_E_bmw failed on cross-process float-level differences (also in the unmodified
# reference); run the remaining equality gates (recorded, not stopping), then visualisation and analysis.
set -Euo pipefail
w=$HOME/rest_apf129; r=$w/results; cd "$w"
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
src=$w/repo/experiments/ecro_apf129
st() { echo "$1 $(date -u +%FT%TZ)" >> "$w/logs/chain129.state"; }
trap "rc=\$?; echo \"A2B_CHAIN_END rc=\$rc \$(date -u +%FT%TZ)\" >> $w/logs/chain129.state" EXIT
stage() { local name=$1 outp=$2; shift 2
    if [[ -e "$outp" ]]; then st "SKIP $name"; return 0; fi
    st "START $name"; ./run129.sh "$name" "$@"
    if ! grep -q "^DONE" "$w/logs/$name.status"; then st "FAILED $name"; return 1; fi
    st "DONE $name"; }
gate() { local n=$1; shift
    if (cd "$src" && "$py" -B a2check129.py "$@") > "$w/logs/$n.log" 2>&1; then st "GATE_PASS $n"; else st "GATE_FAIL $n"; fi; }
st "A2B_START"
for c in lr3 H1 H2 H3; do gate "a2_gate_E_$c" same "$r/E_preA2/E_${c}_T0.npz" "$r/E/E_${c}_T0.npz" "$w/logs/a2_gate_E_$c.json"; done
for f in $(ls "$r/G_preA2/E" | grep "^E_lr3_.*\.npz$"); do gate "a2_gate_G_${f%.npz}" same "$r/G_preA2/E/$f" "$r/G/E/$f" "$w/logs/a2_gate_G_${f%.npz}.json"; done
for c in bmw lr3 H1 H2 H3; do stage "viz_$c" "$r/viz/viz_$c.npz" viz129.py "$r" "$c" || exit 1; done
stage analysis "$r/analysis/analysis.json" analyze129.py "$r" || exit 1
st "COMPLETE"
