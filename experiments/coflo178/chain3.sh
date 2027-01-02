#!/bin/bash
# chain3.sh: what was left of worklog 178 after the PC stopped at 22:18 (chain2.sh had begun the first arm of the Spaceship; its rows were lost): Living Room 3 once more with all five arms in one launch (the
# sparse form after a006aca2), the tests of the relation, the Spaceship among pillars (two launches: an arm takes longer there), the Dining Room, the tests of the kept factors and of the generator.
# One launch after the other; each takes the GPU lock by itself.
H=$(cd "$(dirname "$0")" && pwd -W); O=C:/Projects/ReST-GI/results/coflo178; cd "$H/../.."
echo "lr3 $(date +%T)" > $O/chain3.log
bash experiments/coflo178/arms.sh frames_lr3 330 lr3 dense_0 sparse_0 exact_0 dense_1 sparse_1
echo "tests $(date +%T)" >> $O/chain3.log
bash experiments/coflo178/run.sh tests_relation_final 200 run_tests.py test_coflo_cluster_relation
echo "pillars $(date +%T)" >> $O/chain3.log
bash experiments/coflo178/arms.sh frames_pillars 480 pillars dense_0 sparse_0 exact_0
bash experiments/coflo178/arms.sh frames_pillars_b 360 pillars dense_1 sparse_1
echo "dining $(date +%T)" >> $O/chain3.log
bash experiments/coflo178/arms.sh frames_dining 480 dining dense_0 sparse_0 exact_0
bash experiments/coflo178/arms.sh frames_dining_b 360 dining dense_1 sparse_1
echo "tests $(date +%T)" >> $O/chain3.log
bash experiments/coflo178/run.sh tests_kept_factors 400 run_tests.py test_coflo_kept_factors
bash experiments/coflo178/run.sh tests_relation_generator 300 run_tests.py test_coflo_relation_generator
echo "end $(date +%T)" >> $O/chain3.log
