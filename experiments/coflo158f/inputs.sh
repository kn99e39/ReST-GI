#!/bin/bash
export COFLO140_LR3=C:/Projects/ReST-GI/results/coflo140a/from69/scene_lr3_local/scene_local.xml; cd /c/Projects/ReST-GI; W=C:/Projects/ReST-GI/results/spaceship/three/foot; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb COFLO158_PATHS=2
for w in "$@"; do for k in old new; do R=C:/Projects/ReST-GI; [ $k = new ] && R=C:/Projects/ReST-GI_wt158f; L=results/spaceship/three/foot/inputs/${w}_$k.log
  if [ $w = dining ]; then COFLO152_PATH=$R COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz bash results/coflo150a/dining.sh -t 90 $R $L C:/Projects/ReST-GI/results/coflo155a/on_path.py $W/inputs.py dining $W/inputs/${w}_$k.pt
  else PYTHONPATH=$R bash results/coflo150a/gpu.sh -t ${T:-90} external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 $W/inputs.py $w $W/inputs/${w}_$k.pt > $L 2>&1 < /dev/null; fi
  grep "patches, code\|Error" $L | cut -c1-260; done; done
external/8dna26/.venv-cu128/Scripts/python.exe $W/inputs_cmp.py "$@" < /dev/null
