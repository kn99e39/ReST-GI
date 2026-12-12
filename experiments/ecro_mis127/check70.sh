#!/usr/bin/env bash
# vislab70 readiness chain for the WL127 copy (non-evidence). Runs, in order: environment / device check, the unchanged
# test127 modes (gate; units bmw, lr3; pilot / mini / render lr3, bmw, as on LabServer69), regeneration of the pilot
# panel-0 replica-0 banks at the evidence seeds, and the comparison with the LabServer69 dev reports. Dev root
# ~/rest_mis127_dev70; status in its status file. GPU 0 only. Start it with run70.sh (container; env70.sh is sourced
# there and again here):  run70.sh wl127-check70 ~/rest_mis127/repo/experiments/ecro_mis127/check70.sh
set -Eeuo pipefail
source "$HOME/rest_mis127/env70.sh"
D="$HOME/rest_mis127_dev70"
R="$D/results"
L="$D/logs"
mkdir -p "$R" "$L"
step=start
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" >"$D/status.tmp"; mv "$D/status.tmp" "$D/status"; }
trap 'rc=$?; if ((rc)); then state "FAILED:$rc:$step"; fi; kill ${mon:-} 2>/dev/null || true' EXIT
state "RUNNING:$$"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 >>"$L/gpu0.csv" &
mon=$!
T="$WL127_SRC/test127.py"
C="$WL127_SRC/check70.py"
E="$WL127_ROOT/results"
run() { step="$1"; shift; echo "$(date -u +%FT%TZ) $step" >>"$L/progress.log"; state "RUNNING:$$:$step"; "$WL127_PY" -B "$@" >"$L/$step.log" 2>&1; }
run env "$C" env "$R"
run gate "$T" gate "$R" "$E" bmw
for s in bmw lr3; do run "units_$s" "$T" units "$R" "$E" "$s"; done
for s in lr3 bmw; do
    for m in pilot mini render; do run "${m}_$s" "$T" "$m" "$R" "$E" "$s"; done
done
run banks "$C" banks "$R" "$E"
run compare "$C" compare "$R" "$WL127_ROOT/ref69_dev"
echo "$(date -u +%FT%TZ) done" >>"$L/progress.log"
state COMPLETE
