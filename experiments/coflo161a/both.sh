#!/bin/bash
# both.sh NAME [d|s|ds]: results/coflo161a/NAME.py on the worktree's code for the scenes, one after the other through the lock
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo161a; N=C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt; w=${2:-ds}
export COFLO158_GENERATOR=C:/Projects/ReST-GI_wt144/results/coflo140c/spaceship/generator.pt COFLO158_BUDGET=256 COFLO158_PATHS=2
[[ $w == *d* ]] && bash results/coflo161a/run/dining.sh -t 60 results/coflo161a/$1_d.log $O/$1.py dining none &
sleep 1; [[ $w == *s* ]] && bash results/coflo161a/run/ship.sh -t 60 results/coflo161a/$1_s.log $O/$1.py ship $N &
wait; date; for n in d s; do [[ $w == *$n* ]] && { echo "== $n"; grep -v "^\[" results/coflo161a/$1_$n.log | tail -${3:-8} | cut -c1-400; }; done
