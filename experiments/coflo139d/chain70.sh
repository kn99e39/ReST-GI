#!/bin/bash
# WL139D chain on vislab70 GPU 1: 64-spp camera/memory check at a tiny budget, then the full run (both halves)
R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "chain start $(date +%T)" > $D/chain.status
$R smoke64 run $D/smoke64 halves=0 launches=2 packets=262144 p_launches=2 p_packets=262144 spp=64 only=P1,C2 || { echo "smoke64 failed $(date +%T)" >> $D/chain.status; exit 1; }
grep -q "exit 0" $D/smoke64.status || { echo "smoke64 failed $(date +%T)" >> $D/chain.status; exit 1; }
echo "smoke64 ok $(date +%T)" >> $D/chain.status
$R main run $D/main halves=0,1
echo "chain end $(date +%T) $(tail -1 $D/main.status)" >> $D/chain.status
