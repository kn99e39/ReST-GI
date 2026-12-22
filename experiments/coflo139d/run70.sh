#!/bin/bash
# WL139D launcher on vislab70 GPU 1 (RTX 3080 Ti): run70.sh NAME ARGS...  (detached by the caller with setsid nohup)
NAME=$1; shift
cd ~/ReST-GI
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUTF8=1 COFLO_FROZEN=$HOME/ReST-GI
LOG=/ssd/nd/rest_coflo139d/$NAME.log
echo "start $(date +%T)" > /ssd/nd/rest_coflo139d/$NAME.status
~/NeuralShaderDemo/external/8dna26/.venv/bin/python -u -B experiments/coflo139d/pass139d.py "$@" > $LOG 2>&1
echo "exit $? $(date +%T)" >> /ssd/nd/rest_coflo139d/$NAME.status
