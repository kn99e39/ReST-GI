#!/bin/bash
# restir_stage.sh <choose|main>: Falcor's runs of one stage. The scenes make their shaders and images two at a time; the times follow one after another, each alone on the card
R=C:/Projects/Baseline_Benchmark; r=/c/Projects/Baseline_Benchmark; S=$1; cd "$(dirname "$0")/../restirpt_enhanced" || exit 1
root() { [ "$1" = lr3 ] && echo "$R/lr3" || echo "$R"; }
rm -f $r/go_* $r/lr3/go_* $r/idle_* $r/lr3/idle_*
say() { echo "$(date '+%F %T') $*"; }
pair() {
  for s in "$@"; do say "$s begins"; bash falcor_batch.sh "$(root $s)" "$(root $s)/plan_restir_$S.jsonl" $s > $r/falcor_${S}_$s.log 2>&1 & done
  for s in "$@"; do until grep -aq "ready to be timed\|nothing to do\|^Traceback" $r/falcor_${S}_$s.log; do sleep 2; done; say "$s has its images"; done
  for s in "$@"; do touch "$(root $s)/go_$s"; until grep -aq " done$\|nothing to do\|^Traceback" $r/falcor_${S}_$s.log; do sleep 2; done; say "$s is timed"; done
  wait
}
pair ship dining; pair pillars lr3; pair floor
say "Falcor's stage $S ends"
