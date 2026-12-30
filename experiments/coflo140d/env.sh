# env.sh: sourced by the scripts of this folder on LabServer69 (worklog 140D: the present kind of generator on the partition of 141B, commit 40b54bcc)
D=$HOME/rest_coflo140/dev/at140d; T=$D/tree; F=$HOME/rest_coflo140/dev/free; O=$HOME/rest_coflo140/dev/at154
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PATH=$HOME/rest_coflo140/bin:$PATH MI_DEFAULT_VARIANT=cuda_ad_rgb PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COFLO140B_DEVICE=${COFLO140B_DEVICE:-.45} COFLO140B_KEPT=$D/kept COFLO140B_TRACED=$D/traced COFLO140B_TRAINED=$D/trained COFLO140B_REFS=$O/refs PYTHONPATH=$D:$T:$T/experiments/coflo140b:$T/experiments/coflo140
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
