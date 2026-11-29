#!/usr/bin/env bash
# WL111A owner-requested addition: WL110 re-analysis with the corrected S0 H1 / H2 (host CPU only; numpy / matplotlib from
# the host venv; no GPU). The WL110 analysis code (analyze111.py, figs111.py) is run unchanged.
#   1 reproduce   analyze111 on the original WL110 evidence -> must equal the committed WL110 summary111.json
#   2 merged      original WL110 evidence with quality/S0_H1*, S0_H2* replaced by the corrected run -> analysis + figures
#   3 compare     original vs corrected records; V0 environment control
set -eu -o pipefail
R=$HOME/rest_sss101a
O=$R/results/ecro_recon111a
B=$R/experiments/bench111
A=$R/experiments/ecro_recon111a
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
W=$O/wl110_orig
M=$O/wl110_merged
export MPLCONFIGDIR=$R/results/ecro_recon111/mpl
cd "$B"
nice "$py" analyze111.py "$W/evidence" "$W/lr3" "$O/wl110_repro" > "$O/logs/w110_repro.log" 2>&1
"$py" - "$W/analysis/summary111.json" "$O/wl110_repro/summary111.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print("REPRODUCED" if a == b else "REPRO_DIFF", flush=True)
PY
rm -rf "$M"; mkdir -p "$M/evidence/quality"
for d in timing dynamic; do ln -s "$W/evidence/$d" "$M/evidence/$d"; done
for f in "$W"/evidence/quality/*; do case $(basename "$f") in S0_H1*|S0_H2*) ;; *) ln -s "$f" "$M/evidence/quality/";; esac; done
for f in "$O"/wl110fix/quality/S0_H1* "$O"/wl110fix/quality/S0_H2*; do ln -s "$f" "$M/evidence/quality/"; done
nice "$py" analyze111.py "$M/evidence" "$W/lr3" "$O/wl110fix_analysis" > "$O/logs/w110_fixanalysis.log" 2>&1
nice "$py" figs111.py "$M/evidence" "$W/lr3" "$O/wl110fix_analysis/summary111.json" "$O/wl110fix_analysis/figures" > "$O/logs/w110_fixfigs.log" 2>&1
cd "$A"
"$py" wl110cmp_r111a.py "$W/evidence/quality" "$O/wl110fix/quality" "$O/wl110fix_analysis/compare111A.json"
echo W110_ANALYSIS_COMPLETE
