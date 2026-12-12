# WL127 environment on vislab70 ("70"); sourced inside the run70.sh container (do not execute it). Same interpreter,
# Mitsuba / Dr.Jit install and libatomic as the LabServer69 chains (chain69.sh), plus the GPU pin: host GPU 0
# (RTX 3090) only. GPU 1 belongs to other projects and must never be used. The host itself (CentOS 7, glibc 2.17)
# cannot load Dr.Jit 1.3.1 (needs glibc >= 2.27); run70.sh provides glibc 2.35.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset WL102_AREA_FLOOR WL114A_DEV WL118B_ORIG_LOOP
WL127_ROOT="$HOME/rest_mis127"
WL127_SRC="$WL127_ROOT/repo/experiments/ecro_mis127"
WL127_PY="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
export WL127_ROOT WL127_SRC WL127_PY
