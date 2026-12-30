#!/bin/bash
# hold.sh PID: detached: BMW27's trainings (train.sh, PID) do not begin beside the Dining Room's: both together do not fit on the card, and a full card stops Dr.Jit 0.4.6 for good
D=$HOME/rest_coflo140/dev/at160b; p=$1; S=$D/dining.status; grep -q train.sh /proc/$p/cmdline || { echo "hold: $p is not train.sh" >> $S; exit 1; }
until grep -q "tests lr3" $D/train.status; do sleep 1; done; kill -STOP $p; echo "hold: BMW27's trainings wait $(date +%T)" >> $S
until grep -q "ALL DONE dining" $S; do sleep 3; done; kill -CONT $p; echo "hold: BMW27's trainings go on $(date +%T)" >> $S
