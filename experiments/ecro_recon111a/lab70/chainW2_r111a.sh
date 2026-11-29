#!/usr/bin/env bash
# WL111A owner-requested addition, follow-up of chainW (waits for its COMPLETE): (1) T_PHYSICAL of H1 / H2 against the
# corrected WL110 references (physfix_r111a.py; RTX 3080 Ti, guarded, one process), (2) WL110 re-analysis on the host CPU
# (w110analysis_r111a.sh), (3) WL111A figures / package regenerated with the corrected H1 / H2 physical panels.
set -eu -o pipefail
R=$HOME/rest_sss101a
L=$R/experiments/ecro_recon111a/lab70
O=$R/results/ecro_recon111a
GTI=GPU-746555dc-08d4-ae98-4ba9-cc74672b34e1
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
st() { printf '%s %s\n' "$(date -Iseconds)" "$*" >> "$O/chainW2.state"; }
st "WAIT chainW"
until grep -qE '^[^ ]+ (COMPLETE|FAILED)' "$O/chainW.state"; do sleep 30; done
grep -q 'COMPLETE' "$O/chainW.state" || { st "STOP chainW failed"; exit 1; }
grep -q '"camera_check_pass": true' "$O/wl110fix/check.json" || { st "STOP camera check failed"; exit 1; }
st "RUNNING physfix"
"$py" "$R/experiments/ecro_recon111a/guard_r111a.py" --name recon111a_W_physfix --log "$O/logs/guard_W_physfix.jsonl" \
  --free 120 --poll 2 --container recon111a_W_physfix --gpu-uuid "$GTI" --idle-file "$O/gpumon_ti.json" -- \
  env WL111A_GPU=$GTI "$L/run_r111a.sh" W_physfix physfix_r111a.py > "$O/logs/W_physfix.log" 2>&1 || { st "FAILED physfix"; exit 1; }
st "DONE physfix"
st "RUNNING w110analysis"
bash "$L/w110analysis_r111a.sh" > "$O/logs/w110analysis.log" 2>&1 || { st "FAILED w110analysis"; exit 1; }
st "DONE w110analysis"
cd "$R/experiments/ecro_recon111a"
rm -rf "$O/final/figs" "$O/final/package"
RECON111_ROOT=$R/results/ecro_recon111 MPLCONFIGDIR=$R/results/ecro_recon111/mpl nice "$py" figs_r111a.py "$O/final" "$O/final/figs" "$(cat "$O/final_commit.txt")" > "$O/logs/figsF.log" 2>&1 || { st "FAILED figs"; exit 1; }
st "COMPLETE"
