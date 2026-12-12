#!/usr/bin/env bash
# WL127A Amendment 1 relaunch rule (execution only): relaunch the unchanged chain70a.sh B on LabServer69 after a CUDA
# out-of-memory failure on the shared RTX 3090. It waits until the GPU has FREE_MIB free (BMW27 trainer peak ~12.8 GB
# allocated), then launches the chain. Completed runs skip through their result.json; a run without a checkpoint restarts
# at step 0. It retries only when the failure is an out-of-memory error in a training or evaluation log written during
# that attempt; any other failure ends it. Deployed outside the frozen tree as ~/rest_mis127a/relaunch69_oom.sh:
#   cd ~/rest_mis127a && setsid nohup bash relaunch69_oom.sh > results/logs/relaunch_B.out 2>&1 < /dev/null &
set -Euo pipefail
W="$HOME/rest_mis127a"
R="$W/results"
C="$W/repo/experiments/ecro_mis127a/chain70a.sh"
FREE_MIB=${FREE_MIB:-14500}
TRIES=${TRIES:-6}
export WL127A_HOST_GPU=69 WL127A_GPU_NAME="NVIDIA GeForce RTX 3090 (LabServer69)" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo $$ >"$W/relaunch.pid"
note() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" >>"$R/logs/placement.log"; }
state() { printf '%s %s phase=B gpu=69\n' "$(date -u +%FT%TZ)" "$1" >"$W/status.tmp"; mv "$W/status.tmp" "$W/status"; }
free_mib() { nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
for ((try = 1; try <= TRIES; try++)); do
    state "WAITING_MEMORY:$$ try=$try need_free_mib=$FREE_MIB"
    waited=0
    while f=$(free_mib || echo 0); ((${f:-0} < FREE_MIB)); do
        if ((waited % 600 == 0)); then note "relaunch try=$try waiting: free $f MiB < $FREE_MIB MiB"; fi
        sleep 30
        waited=$((waited + 30))
    done
    note "relaunch try=$try: free $(free_mib) MiB; launching chain70a.sh B (unchanged)"
    marker="$W/.relaunch_try$try"
    touch "$marker"
    bash "$C" B
    rc=$?
    if ((rc == 0)); then
        note "relaunch try=$try: chain ended rc=0"
        exit 0
    fi
    oom=$(find "$R/logs/train" -name '*.log' -newer "$marker" -exec tail -n 8 {} + 2>/dev/null | grep -c 'OutOfMemoryError' || true)
    if ((oom == 0)); then
        note "relaunch try=$try: chain failed rc=$rc, not an out-of-memory failure; no retry"
        exit "$rc"
    fi
    note "relaunch try=$try: chain failed rc=$rc with a CUDA out-of-memory error; retrying"
done
note "relaunch: $TRIES out-of-memory attempts, giving up"
state "FAILED:OOM_RETRIES_EXHAUSTED"
exit 1
