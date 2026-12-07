#!/bin/bash
# WL118B package addition: pt114a-semantics reference + collapsed-checkpoint ECRO frames at the six Blender cameras (65,536 spp).
set -E
cd /c/Projects/ReST-GI
PY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
R=results/ecro_bmw118b
mkdir -p $R/primary/frames $R/primary/logs
PYTHONIOENCODING=utf-8 $PY experiments/ecro_bmw118b/frames118b.py $R/scene_v2/scene_bmw118b.xml $R/scene_v2/export_bmw118b.json \
  $R/primary/data $R/dev/probe_full/train $R/primary/frames 65536 65536 > $R/primary/logs/frames.log 2>&1
echo "EXIT $?" >> $R/primary/logs/frames.log
