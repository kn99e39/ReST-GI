#!/bin/bash
# WL118B stabilisation probes on the 12 full-spp items: S-b single-first (1000 of 2000 steps), S-a global-detach (1500 steps).
set -E
R=/c/Projects/ReST-GI; cd $R
PY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
L=results/ecro_bmw118b/primary/logs; PD=results/ecro_bmw118b/dev/probe_full
WL118B_SINGLE_FIRST=1000 WL114C_CKPT_EVERY=100000 $PY -u experiments/ecro_bmw118b/train118b.py $PD/data $PD/aux118b.npz $PD/train_Sb 2000 > $L/probe_Sb.log 2>&1
echo "PROBE_DONE Sb $?" >> $L/chain_stab.status
WL118B_GDETACH=1 WL114C_CKPT_EVERY=100000 $PY -u experiments/ecro_bmw118b/train118b.py $PD/data $PD/aux118b.npz $PD/train_Sa 1500 > $L/probe_Sa.log 2>&1
echo "PROBE_DONE Sa $?" >> $L/chain_stab.status
