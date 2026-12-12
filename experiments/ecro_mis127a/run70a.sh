#!/usr/bin/env bash
# Starts one detached WL127A job on vislab70 ("70") on a chosen host GPU and returns. Usage (on the vislab70 host, as nd):
#     run70a.sh GPU NAME SCRIPT [ARGS...]        GPU = 0 (RTX 3090, 24 GB) or 1 (RTX 3080 Ti, 12 GB)
# Identical to ../ecro_mis127/run70.sh (container, OptiX driver mounts, env70.sh) except that the host GPU is a
# parameter. GPU sharing rule set by the owner on 2026-12-12: whoever is on the 3090, the other project uses the
# 3080 Ti where it can, and a side that needs the 3090 asks and the other moves to the 3080 Ti where it can. Inside
# the container only the chosen GPU is visible, so env70.sh's CUDA_VISIBLE_DEVICES=0 selects it; WL127A_HOST_GPU and
# WL127A_GPU_NAME record which one ran. Follow the job through the status / log files SCRIPT writes and remove the
# container after it has exited (`docker rm NAME`).
set -euo pipefail
(($# >= 3)) || { sed -n 2,3p "$0"; exit 2; }
gpu=$1
name=$2
shift 2
[[ $gpu == 0 || $gpu == 1 ]] || { echo "GPU must be 0 or 1" >&2; exit 2; }
image=${WL127_IMAGE:-restgi/wl127-base:ubuntu22.04-cuda12.1.1}
driver=$(nvidia-smi -i "$gpu" --query-gpu=driver_version --format=csv,noheader)
gname=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
lib=/usr/lib/x86_64-linux-gnu
for f in /usr/share/nvidia/nvoptix.bin /usr/lib64/libnvidia-gpucomp.so.$driver /usr/lib64/libnvidia-nvvm.so.$driver; do
    [[ -r $f ]] || { echo "missing host driver file $f" >&2; exit 3; }
done
docker run -d --name "$name" --label restgi.wl127=1 --label "restgi.wl127a.gpu=$gpu" \
    --gpus "\"device=$gpu\"" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    -e WL127A_HOST_GPU="$gpu" -e WL127A_GPU_NAME="$gname" \
    -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro \
    -v "/usr/lib64/libnvidia-gpucomp.so.$driver:$lib/libnvidia-gpucomp.so.$driver:ro" \
    -v "/usr/lib64/libnvidia-nvvm.so.$driver:$lib/libnvidia-nvvm.so.$driver:ro" \
    -v "/usr/lib64/libnvidia-nvvm.so.$driver:$lib/libnvidia-nvvm.so.4:ro" \
    --user "$(id -u):$(id -g)" -e HOME="$HOME" -v "$HOME:$HOME" -w "$HOME" --ipc=host --pid=host \
    "$image" bash -c 'source "$HOME/rest_mis127/env70.sh" && exec bash "$@"' run70a "$@"
