#!/usr/bin/env bash
# Starts one detached WL127 job on vislab70 ("70") and returns. Usage (on the vislab70 host, as nd):
#     run70.sh NAME SCRIPT [ARGS...]
# SCRIPT runs with bash inside a container after env70.sh is sourced. The container survives the ssh session; follow
# the job through the status / log files SCRIPT writes, `docker ps -a --filter name=NAME`, and remove it after it has
# exited (`docker rm NAME`).
#
# Why a container: the host is CentOS 7 (glibc 2.17); the Mitsuba 3.8.0 / Dr.Jit 1.3.1 install used on LabServer69
# needs glibc >= 2.27. The Ubuntu 22.04 image supplies glibc 2.35; the home directory is mounted at the same path,
# so the interpreter, venv, code, scenes and results are the LabServer69-identical copies under ~ (no image changes).
# Only host GPU 0 (RTX 3090) is passed in; GPU 1 belongs to other projects. The host's nvidia-container-toolkit
# (1.11.0) does not inject the R550 OptiX pieces nvoptix.bin, libnvidia-gpucomp and libnvidia-nvvm; without them every
# OptiX pipeline fails with OPTIX_ERROR_INTERNAL_COMPILER_ERROR, so they are mounted read-only from the host driver.
set -euo pipefail
(($# >= 2)) || { sed -n 2,4p "$0"; exit 2; }
name=$1
shift
image=${WL127_IMAGE:-restgi/wl127-base:ubuntu22.04-cuda12.1.1}
driver=$(nvidia-smi -i 0 --query-gpu=driver_version --format=csv,noheader)
lib=/usr/lib/x86_64-linux-gnu
for f in /usr/share/nvidia/nvoptix.bin /usr/lib64/libnvidia-gpucomp.so.$driver /usr/lib64/libnvidia-nvvm.so.$driver; do
    [[ -r $f ]] || { echo "missing host driver file $f" >&2; exit 3; }
done
docker run -d --name "$name" --label restgi.wl127=1 \
    --gpus '"device=0"' -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro \
    -v "/usr/lib64/libnvidia-gpucomp.so.$driver:$lib/libnvidia-gpucomp.so.$driver:ro" \
    -v "/usr/lib64/libnvidia-nvvm.so.$driver:$lib/libnvidia-nvvm.so.$driver:ro" \
    -v "/usr/lib64/libnvidia-nvvm.so.$driver:$lib/libnvidia-nvvm.so.4:ro" \
    --user "$(id -u):$(id -g)" -e HOME="$HOME" -v "$HOME:$HOME" -w "$HOME" --ipc=host --pid=host \
    "$image" bash -c 'source "$HOME/rest_mis127/env70.sh" && exec bash "$@"' run70 "$@"
