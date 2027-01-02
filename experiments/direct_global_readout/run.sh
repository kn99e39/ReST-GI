#!/usr/bin/env bash
# Run on the local Windows GPU with the repository's existing GPU queue.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/direct_global_readout
script=experiments/direct_global_readout/check_paths.py
mkdir -p "$out"
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb
if [[ ${1:-} != --inside ]]; then
    exec bash results/coflo150a/gpu.sh -t 480 bash experiments/direct_global_readout/run.sh --inside
fi

python=external/8dna26/.venv-cu128/Scripts/python.exe
for scene in original pillars floor; do
    if [[ ! -f "$out/$scene.json" ]]; then
        "$python" results/coflo150a/capped.py 24 "$script" "$scene" "$out/$scene.json" \
            > "$out/$scene.log" 2>&1
    fi
done
printf 'complete\n'
