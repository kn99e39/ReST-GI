#!/usr/bin/env bash
# WL127A development tests on vislab70 GPU 0 (non-evidence; dev root ~/rest_mis127a_dev; dev seeds). Through run70.sh:
#   ~/rest_mis127/repo/experiments/ecro_mis127/run70.sh wl127a-test ~/rest_mis127a/repo/experiments/ecro_mis127a/test70a.sh
set -Eeuo pipefail
source "$HOME/rest_mis127/env70.sh"
S="$HOME/rest_mis127a/repo/experiments/ecro_mis127a"
D="$HOME/rest_mis127a_dev"
R="$D/results"
L="$D/logs"
P="$HOME/rest_mis127_dev70/results"
mkdir -p "$R" "$L"
step=start
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" >"$D/status.tmp"; mv "$D/status.tmp" "$D/status"; }
trap 'rc=$?; if ((rc)); then state "FAILED:$rc:$step"; fi; kill ${mon:-} 2>/dev/null || true' EXIT
state "RUNNING:$$"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 >>"$L/gpu0.csv" &
mon=$!
run() { step="$1"; shift; echo "$(date -u +%FT%TZ) $step" >>"$L/progress.log"; state "RUNNING:$$:$step"; "$WL127_PY" -B "$S/test127a.py" "$@" >"$L/$step.log" 2>&1; }
run seeds seeds "$R"
run pool pool "$R"
run decision decision "$R" "$HOME/rest_mis127/results" "$HOME/rest_mis127/STAGE70_MANIFEST.sha256"
for s in bmw lr3; do
    run "ladder_$s" ladder "$R" "$P" "$s"
    run "own_$s" own "$R" "$P" "$s"
    run "mini_$s" mini "$R" "$P" "$s"
    run "render_$s" render "$R" "$P" "$s"
done
run throughput throughput "$R"
echo "$(date -u +%FT%TZ) done" >>"$L/progress.log"
state COMPLETE
