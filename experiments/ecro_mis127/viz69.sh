#!/usr/bin/env bash
# Post hoc WL127 reviewer visualisation (non-evidence). phase probe: one BMW27 panel / view, one readout (timing);
# phase all: every pilot panel / view of both scenes. Status in ~/rest_mis127/viz/status.
set -Eeuo pipefail
w="$HOME/rest_mis127"
src="$w/repo/experiments/ecro_mis127"
python="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
out="$w/viz"
phase=${1:-probe}
mkdir -p "$out"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset WL102_AREA_FLOOR WL114A_DEV WL118B_ORIG_LOOP
state() { printf '%s %s phase=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" >"$out/status.tmp"; mv "$out/status.tmp" "$out/status"; }
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi' EXIT
state "RUNNING:$$"
if [[ "$phase" == probe ]]; then
    "$python" -B "$src/viz127.py" "$w/results" "$out" bmw --probe >"$out/probe_bmw.log" 2>&1
else
    for scene in bmw lr3; do
        "$python" -B "$src/viz127.py" "$w/results" "$out" "$scene" >"$out/viz_$scene.log" 2>&1
    done
fi
state COMPLETE
