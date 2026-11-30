#!/usr/bin/env bash
# XDT: run one command in a glibc container on vislab70 (copy of WL111A ctr_r111a.sh: host venv / Mitsuba / code bind-mounted at
# their own paths), RTX 3090 only (UUID). usage: ctr_xdt.sh NAME CMD ARGS...
set -eu
name=$1; shift
IMAGE=sha256:6fd6ebbd05fc4cf5dc3a789c47e42f4d787cb9c90fe5d29835875a934680271d   # python:3.10-bookworm
GPU3090=GPU-ab3bc073-096c-6d0b-a304-13cef177a843
L=/usr/lib/x86_64-linux-gnu
exec docker run --rm --init --name "$name" --hostname lab70-xdt \
  --gpus "\"device=$GPU3090\"" -e NVIDIA_DRIVER_CAPABILITIES=all \
  -u 1014:1014 -v /home/nd:/home/nd -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
  -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro \
  -v /usr/lib64/libnvidia-gpucomp.so.550.54.15:$L/libnvidia-gpucomp.so.550.54.15:ro \
  -v /usr/lib64/libnvidia-nvvm.so.550.54.15:$L/libnvidia-nvvm.so.4:ro \
  -e HOME=/home/nd -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e MPLCONFIGDIR=/home/nd/rest_xdt/tmp -e TMPDIR=/home/nd/rest_xdt/tmp \
  -w "$PWD" "$IMAGE" "$@"
