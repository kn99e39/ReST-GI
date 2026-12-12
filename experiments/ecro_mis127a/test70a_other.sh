#!/usr/bin/env bash
# WL127A development check of the other host GPU (non-evidence; after test70a.sh has produced the throughput chunks):
#   ~/rest_mis127a/repo/experiments/ecro_mis127a/run70a.sh 1 wl127a-test1 ~/rest_mis127a/repo/experiments/ecro_mis127a/test70a_other.sh
set -Eeuo pipefail
source "$HOME/rest_mis127/env70.sh"
S="$HOME/rest_mis127a/repo/experiments/ecro_mis127a"
D="$HOME/rest_mis127a_dev"
L="$D/logs"
g=${WL127A_HOST_GPU:-x}
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" >"$D/status_gpu$g.tmp"; mv "$D/status_gpu$g.tmp" "$D/status_gpu$g"; }
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi; kill ${mon:-} 2>/dev/null || true' EXIT
state "RUNNING:$$"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 >>"$L/gpu${g}_other.csv" &
mon=$!
"$WL127_PY" -B "$S/test127a.py" othergpu "$D/results" >"$L/othergpu_$g.log" 2>&1
state COMPLETE
