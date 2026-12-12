#!/usr/bin/env bash
# WL127A evidence chain on vislab70 (protocol127a.json). One phase per launch, each released separately (GPU-time
# coordination with the VisModeling session; holds are scheduling only). GPU 0 = RTX 3090, GPU 1 = RTX 3080 Ti:
#   ~/rest_mis127a/repo/experiments/ecro_mis127a/run70a.sh GPU wl127a-A ~/rest_mis127a/repo/experiments/ecro_mis127a/chain70a.sh A [WORKERS]
# Every stage skips outputs that already exist (atomic writes), so a stopped phase resumes by relaunching it, also on
# the other GPU. Status in ~/rest_mis127a/status; logs in ~/rest_mis127a/results/logs.
set -Eeuo pipefail
source "$HOME/rest_mis127/env70.sh"
phase=${1:?phase A, B or C}
workers=${2:-3}
W="$HOME/rest_mis127a"
S="$W/repo/experiments/ecro_mis127a"
R="$W/results"
P="$HOME/rest_mis127/results"
mkdir -p "$R/logs"
state() { printf '%s %s phase=%s gpu=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" "${WL127A_HOST_GPU:-?}" >"$W/status.tmp"; mv "$W/status.tmp" "$W/status"; }
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi; kill ${mon:-} 2>/dev/null || true' EXIT
state "RUNNING:$$"
total=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits)
printf '%s launch phase=%s workers=%s host_gpu=%s name=%s total_mib=%s\n' "$(date -u +%FT%TZ)" "$phase" "$workers" \
    "${WL127A_HOST_GPU:-?}" "${WL127A_GPU_NAME:-?}" "$total" >>"$R/logs/placement.log"
if [[ $phase != A ]] && ((total < 20000)); then
    echo "phase $phase trains BMW27 (peak ~13-14 GB); this GPU has $total MiB" >>"$R/logs/placement.log"
    exit 4
fi
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 \
    >>"$R/logs/gpu${WL127A_HOST_GPU:-x}_$phase.csv" &
mon=$!
"$WL127_PY" -B "$S/experiment127a.py" "$R" "$P" --phase "$phase" --manifest "$HOME/rest_mis127/STAGE70_MANIFEST.sha256" \
    --workers "$workers" --dataset-workers 6 >>"$R/logs/experiment_$phase.log" 2>&1
state "DONE:$(tail -n 1 "$R/logs/experiment_$phase.log")"
