export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 RT117_FREEZE=0
export RT117_MI_DIR=$HOME/rest_dyn101/external/mi_3.8.0
export LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:$HOME/rest_dyn101/external/xb69_gcc11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/NeuralShaderDemo/external/relightable-neural-assets/.venv/bin/python
R=$HOME/rest_glass132a; D=$R/repo/experiments/ecro_glass132a
