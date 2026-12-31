#!/bin/bash
# chain.sh SCENE: teach.sh, then the comparison of worklog 158E (against.py: time, and the images of frames 0, 16 and 32) with the scene's generator and without one
cd /c/Projects/ReST-GI; s=$1; O=results/coflo162/three; W=C:/Projects/ReST-GI/$O; bash experiments/coflo162/teach.sh $s; [ -f $O/reconstructor_$s.pt ] || exit 1
bash experiments/coflo162/run.sh $s against_${s}_gen 230 against.py $W/reconstructor_$s.pt $W/against_${s}_gen.json; PLAIN=1 bash experiments/coflo162/run.sh $s against_${s}_plain 230 against.py $W/reconstructor_$s.pt $W/against_${s}_plain.json
grep -h "samples:\|Error" $O/against_${s}_*.log | cut -c1-220 >> $O/teach.status; echo "$(date '+%F %T') $s compared" >> $O/teach.status
