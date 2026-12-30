#!/bin/bash
# tests.sh NAME TESTS..: test files (without test_coflo_) of the worktree wt161a through the lock
cd /c/Projects/ReST-GI; n=$1; shift; bash results/coflo161a/run/t.sh $n $(for t in "$@"; do echo tests.test_coflo_$t; done); echo "$n: $(grep -E '^Ran|^OK|^FAILED|^exit|^ERROR|^FAIL' results/coflo161a/t_$n.log | tr '\n' ' ')"
