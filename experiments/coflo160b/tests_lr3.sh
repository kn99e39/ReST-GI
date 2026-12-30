#!/bin/bash
# tests_lr3.sh PID: detached: the tests of LR3 again after base.py was mended, between the views and the Dining Room's training (dining_new.sh, PID, stands still for that long)
. $(dirname $0)/env.sh; cd $D; S=$D/train.status; say() { echo "$* $(date +%T)" >> $S; }; p=$1; grep -q dining_new /proc/$p/cmdline || { say "tests_lr3: $p is not dining_new.sh"; exit 1; }
kill -STOP $p; until grep -q "ALL DONE views" $HOME/rest_coflo140/dev/b141/status_views 2>/dev/null; do sleep 1; done; g=$D/trained/lr3
COFLO140B_DEVICE=.38 timeout 600 $PY -u -B tests.py lr3 out/tests_lr3_1.json $(for k in plain_1 relative_1 labelled_1; do echo $k=$g/$k/generator.pt; done) > out/tests_lr3_1.log 2>&1; say "again: tests of lr3 exit $?"; kill -CONT $p
