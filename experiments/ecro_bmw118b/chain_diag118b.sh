#!/bin/bash
# WL118B collapse attribution: pause data generation, init-time loss/gradient attribution (BMW vs LR3), two arm probes on the
# 12 full-spp items (emitter-masked loss, 700 steps; 10x warmup, 1500 steps), resume generation.
set -E
R=/c/Projects/ReST-GI; cd $R
PY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
L=results/ecro_bmw118b/primary/logs; PD=results/ecro_bmw118b/dev/probe_full
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*gen118b.py*' } | ForEach-Object { try { Stop-Process -Id \$_.ProcessId -Force -ErrorAction Stop } catch {} }"
sleep 5
$PY -u experiments/ecro_bmw118b/diag118b.py $PD/data $PD/aux118b.npz results/ecro_lr3_114a/primary/data $PD/diag_init.json 12 > $L/diag_init.log 2>&1
echo "DIAG_DONE $?" >> $L/chain_diag.status
WL118B_MASK=structural WL114C_CKPT_EVERY=100000 $PY -u experiments/ecro_bmw118b/train118b.py $PD/data $PD/aux118b.npz $PD/train_mask 700 > $L/probe_mask.log 2>&1
echo "PROBE_DONE mask $?" >> $L/chain_diag.status
WL118B_WARMUP=5000 WL114C_CKPT_EVERY=100000 $PY -u experiments/ecro_bmw118b/train118b.py $PD/data $PD/aux118b.npz $PD/train_warm5000 1500 > $L/probe_warm.log 2>&1
echo "PROBE_DONE warm5000 $?" >> $L/chain_diag.status
cmd.exe //c "cd /d C:\Projects\ReST-GI && set PYTHONUNBUFFERED=1 && C:\Users\dna10\rest_rt117_venv\Scripts\python.exe -u experiments\ecro_bmw118b\gen118b.py results\ecro_bmw118b\scene_v2\scene_bmw118b.xml results\ecro_bmw118b\primary\data train val test >> results\ecro_bmw118b\primary\logs\gen_main.log 2>&1" &
echo "GEN_RESUMED" >> $L/chain_diag.status
wait
