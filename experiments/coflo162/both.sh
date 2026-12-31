#!/bin/bash
# both.sh: the slot of 2026-12-31: chain.sh for the two scenes among pillars, one after the other, then the table of the three (table.py); the end and the ids of what still runs into three/both.status
cd /c/Projects/ReST-GI; O=results/coflo162/three; echo "$(date '+%F %T') begins, shell $$" > $O/both.status
for s in pillars floor; do bash experiments/coflo162/chain.sh $s; echo "$(date '+%F %T') $s: $([ -f $O/against_${s}_gen.json ] && [ -f $O/against_${s}_plain.json ] && echo compared || echo NOT COMPLETE)" >> $O/both.status; done
echo "$(date '+%F %T') the 5080 is free of this; python processes of it: $(ps -W 2>/dev/null | grep -i "coflo162" | awk '{print $4}' | tr '\n' ' ')" >> $O/both.status
PYTHONUTF8=1 external/8dna26/.venv-cu128/Scripts/python.exe experiments/coflo162/table.py > $O/table.txt 2>&1 < /dev/null; cat $O/both.status $O/table.txt
