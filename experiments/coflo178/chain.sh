#!/bin/bash
# chain.sh: what followed the LR3 launch of worklog 178, one launch after the other (each takes the GPU lock by itself, so the other sessions' programs come between them): BMW27, the Spaceship among pillars, the Dining
# Room, the tests. It goes on only if the launch before it left what it should.
H=$(cd "$(dirname "$0")" && pwd -W); O=C:/Projects/ReST-GI/results/coflo178; cd "$H/../.."
until grep -q "^exit" $O/frames_lr3.log 2>/dev/null; do sleep 5; done
[ "$(grep -c '"ms_4"' $O/frames_lr3.json)" = 5 ] || { echo "LR3 did not leave five arms: stopped" > $O/chain.log; exit 1; }
echo "bmw27 $(date +%T)" > $O/chain.log
bash experiments/coflo178/arms.sh frames_bmw27 480 bmw27 sparse_0 dense_0
if ! grep -q '"ms_4"' $O/frames_bmw27.json 2>/dev/null; then          # neither arm came to its frames at the price of results/bmw_memory: once more where it is known to come further
  echo "bmw27 at 8e-5 $(date +%T)" >> $O/chain.log
  COFLO178_PRICE=8e-5 COFLO178_TAG=_8e-5 bash experiments/coflo178/arms.sh frames_bmw27_8e-5 480 bmw27 sparse_0 dense_0
fi
echo "pillars $(date +%T)" >> $O/chain.log
bash experiments/coflo178/arms.sh frames_pillars 420 pillars dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "dining $(date +%T)" >> $O/chain.log
bash experiments/coflo178/arms.sh frames_dining 360 dining dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "tests $(date +%T)" >> $O/chain.log
bash experiments/coflo178/run.sh tests_relation_final 300 run_tests.py test_coflo_cluster_relation
echo "end $(date +%T)" >> $O/chain.log
