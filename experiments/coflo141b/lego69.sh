#!/bin/bash
# lego69.sh: 141B, Lego on both partitions with 2 and 16 orders of the light, on LabServer69 (24 GB; the RTX 5080's 12 GB do not hold the new one)
B=$HOME/rest_coflo140/dev/b141; R=$B/lego; . $HOME/rest_coflo140/dev/free/env.sh; X=$R/code; E=$X/experiments; S=$B/status_lego; cd $X
sed -i "s#^dr.set_flag(dr.JitFlag.AtomicReduceLocal, False).*#if hasattr(dr.JitFlag, 'AtomicReduceLocal'): dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)#; s#C:/Projects/NRC_Scenes/Scenes/runs/#$R/refs/#" $E/coflo159/lego.py; find $X -name "*.py" -o -name "*.cu" -o -name "*.cuh" | xargs sed -i 's/\r$//'
export COFLO144_LEGO=$R/scene COFLO159_PARTS=$R/parts COFLO159_DEVICE=.92 PYTHONPATH=$X:$E/coflo159:$E/coflo144:$E/coflo140:$E/coflo158
for k in same both; do COFLO159_KEPT=$R/kept_$k COFLO159_OUT=$R/orders_$k.npz timeout 1500 $PY -u -B $E/coflo159/orders.py 2 16 > $R/orders_$k.log 2>&1; echo "lego $k exit $? $(date +%T)" >> $S; done; echo "ALL DONE lego" >> $S
