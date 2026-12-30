#!/bin/bash
# lego69_fit.sh: 141B, Lego on the fitted partition (lego_fit.py's charts), on LabServer69: carrier, tables, the medium's kernel, pictures with 2 and 16 orders, as for the partition without the exceptions
B=$HOME/rest_coflo140/dev/b141; R=$B/lego; . $HOME/rest_coflo140/dev/free/env.sh; X=$R/code; E=$X/experiments; S=$B/status_lego; k=$R/kept_fit; mkdir -p $k; cd $X
[ -e $k/charts ] || ln -s $B/lego_fit $k/charts; cp -n $R/kept_both/material_*.pt $k/
export COFLO144_LEGO=$R/scene COFLO159_PARTS=$R/parts COFLO159_DEVICE=.92 COFLO159_KEPT=$k COFLO159_OUT=$R/orders_fit.npz PYTHONPATH=$X:$E/coflo159:$E/coflo144:$E/coflo140:$E/coflo158
for n in masses sections kernel "orders 2 16"; do set -- $n; s=$1; shift; timeout 2400 $PY -u -B $E/coflo159/$s.py "$@" > $R/fit_$s.log 2>&1; c=$?; echo "lego fit $s exit $c $(date +%T)" >> $S; [ $c = 0 ] || break; done; echo "ALL DONE lego fit" >> $S
