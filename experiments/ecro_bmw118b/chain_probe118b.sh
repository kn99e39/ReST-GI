#!/bin/bash
# WL118B recipe probes on the 12 full-spp items: pause data generation, run 700-step probes, resume generation.
set -E
R=/c/Projects/ReST-GI; cd $R
PY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
L=results/ecro_bmw118b/primary/logs
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*gen118b.py*' } | ForEach-Object { try { Stop-Process -Id \$_.ProcessId -Force -ErrorAction Stop } catch {} }"
sleep 5
for rc in VLR ORIG; do
  WL118B_RECIPE=$rc WL114C_CKPT_EVERY=100000 $PY -u experiments/ecro_bmw118b/train118b.py results/ecro_bmw118b/dev/probe_full/data \
    results/ecro_bmw118b/dev/probe_full/aux118b.npz results/ecro_bmw118b/dev/probe_full/train_$rc 700 > $L/probe_$rc.log 2>&1
  echo "PROBE_DONE $rc $?" >> $L/chain_probe.status
done
cmd.exe //c "cd /d C:\Projects\ReST-GI && set PYTHONUNBUFFERED=1 && C:\Users\dna10\rest_rt117_venv\Scripts\python.exe -u experiments\ecro_bmw118b\gen118b.py results\ecro_bmw118b\scene_v2\scene_bmw118b.xml results\ecro_bmw118b\primary\data train val test >> results\ecro_bmw118b\primary\logs\gen_main.log 2>&1" &
echo "GEN_RESUMED" >> $L/chain_probe.status
wait
