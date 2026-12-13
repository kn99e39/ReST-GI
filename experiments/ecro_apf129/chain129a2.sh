#!/usr/bin/env bash
# WL129 Amendment 2 chain: verify the reference side-test fix, then (after chain129m has ended) archive the pre-fix Module E / G
# outputs, rerun Module E (5 cases) and Module G (5 cases), check that every quantity not reading the projected reference is
# unchanged, then visualisation and analysis. Gates stop the chain; nothing is deleted (pre-fix outputs move to *_preA2).
set -Eeuo pipefail
w=$HOME/rest_apf129; r=$w/results; cd "$w"
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
src=$w/repo/experiments/ecro_apf129
st() { echo "$1 $(date -u +%FT%TZ)" >> "$w/logs/chain129.state"; }
trap 'rc=$?; echo "A2_CHAIN_END rc=$rc $(date -u +%FT%TZ)" >> "$w/logs/chain129.state"' EXIT
stage() {   # stage NAME OUTPUT SCRIPT ARGS...
    local name=$1 outp=$2; shift 2
    if [[ -e "$outp" ]]; then st "SKIP $name"; return 0; fi
    st "START $name"
    ./run129.sh "$name" "$@"
    if ! grep -q '^DONE' "$w/logs/$name.status"; then st "FAILED $name"; return 1; fi
    st "DONE $name"
}
gate() {    # gate LOGNAME MODE ARGS... (a2check129.py)
    local n=$1; shift
    if (cd "$src" && "$py" -B a2check129.py "$@") > "$w/logs/$n.log" 2>&1; then st "GATE_PASS $n"; else st "GATE_FAIL $n"; exit 1; fi
}
st "A2_START"
# 1. verification of the fix (runs concurrently with the end of chain129m)
mkdir -p smoke_a2/carriers; cp -n smoke/carriers/* smoke_a2/carriers/
stage a2_smoke_E "$w/smoke_a2/E/E_D1_T0.json" moduleE129.py "$w/smoke_a2/E" D1 || exit 1
gate a2_gate_smoke same "$w/smoke/E/E_D1_T0.npz" "$w/smoke_a2/E/E_D1_T0.npz" "$w/logs/a2_gate_smoke.json"
stage a2_lr3diag "$r/A2diag/E_lr3_diag.json" diagE129.py "$r/A2diag" lr3 --Q 512 --R 64 --S 32 --kd 32 --spots 1 || exit 1
gate a2_gate_lr3diag lr3diag "$r/A2diag/E_lr3_diag.json" "$w/logs/a2_gate_lr3diag.json"
# 2. wait for chain129m (F and H groups) to end
while pgrep -f "chain129m.sh" > /dev/null; do sleep 30; done
st "A2_AFTER_CHAIN129M"
# 3. archive pre-fix E / G outputs (kept), rerun
[[ -d "$r/E_preA2" ]] || mv "$r/E" "$r/E_preA2"
[[ -d "$r/G_preA2" ]] || { [[ -d "$r/G" ]] && mv "$r/G" "$r/G_preA2" || true; }
for n in E_bmw E_lr3 E_H1 E_H2 E_H3 G_lr3 G_bmw G_H1 G_H2 G_H3; do [[ -f logs/$n.status ]] && mv logs/$n.status logs/$n.status.preA2 || true; done
gE1() { stage E_bmw "$r/E/E_bmw_T0.json" moduleE129.py "$r/E" bmw; }
gE2() { for c in lr3 H1 H2 H3; do stage "E_$c" "$r/E/E_${c}_T0.json" moduleE129.py "$r/E" "$c" || return 1; done; }
gG() {
    for c in lr3 bmw H1 H2 H3; do
        stage "G_$c" "$r/G/G_$c.json.done" moduleG129.py "$r/G" "$c" || return 1
        touch "$r/G/G_$c.json.done"
    done
}
gE1 & p1=$!; gE2 & p2=$!; gG & p3=$!
ok=1; wait $p1 || ok=0; wait $p2 || ok=0; wait $p3 || ok=0
if [[ $ok != 1 ]]; then st "A2_GROUP_FAILED"; exit 1; fi
# 4. quantities that do not read the projected reference must be unchanged by the fix
for c in bmw lr3 H1 H2 H3; do gate "a2_gate_E_$c" same "$r/E_preA2/E_${c}_T0.npz" "$r/E/E_${c}_T0.npz" "$w/logs/a2_gate_E_$c.json"; done
for f in $(ls "$r/G_preA2/E" 2>/dev/null | grep '^E_lr3_.*\.npz$' || true); do
    gate "a2_gate_G_${f%.npz}" same "$r/G_preA2/E/$f" "$r/G/E/$f" "$w/logs/a2_gate_G_${f%.npz}.json"
done
# 5. visualisation and analysis
for c in bmw lr3 H1 H2 H3; do stage "viz_$c" "$r/viz/viz_$c.npz" viz129.py "$r" "$c" || exit 1; done
stage analysis "$r/analysis/analysis.json" analyze129.py "$r" || exit 1
st "COMPLETE"
