#!/bin/bash
# chain2.sh: what was left of worklog 178 when its session ended at 21:30 (chain.sh had come to the Spaceship, whose arms all failed while the renderer was made: scenes178.py had put the ship to rest without
# Mitsuba's scene): the Spaceship among pillars, the Dining Room, Living Room 3 once more with all five arms in one launch (the sparse form after a006aca2), the tests of the relation, of the kept factors and of
# the renderer. One launch after the other; each takes the GPU lock by itself.
H=$(cd "$(dirname "$0")" && pwd -W); O=C:/Projects/ReST-GI/results/coflo178; cd "$H/../.."
echo "pillars $(date +%T)" > $O/chain2.log
bash experiments/coflo178/arms.sh frames_pillars 560 pillars dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "dining $(date +%T)" >> $O/chain2.log
bash experiments/coflo178/arms.sh frames_dining 560 dining dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "lr3 $(date +%T)" >> $O/chain2.log
bash experiments/coflo178/arms.sh frames_lr3 330 lr3 dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "tests $(date +%T)" >> $O/chain2.log
bash experiments/coflo178/run.sh tests_relation_final 200 run_tests.py test_coflo_cluster_relation
bash experiments/coflo178/run.sh tests_kept_factors 400 run_tests.py test_coflo_kept_factors
bash experiments/coflo178/run.sh tests_relation_generator 300 run_tests.py test_coflo_relation_generator
echo "end $(date +%T)" >> $O/chain2.log
