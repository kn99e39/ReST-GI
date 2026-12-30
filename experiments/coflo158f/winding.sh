#!/bin/bash
export COFLO140_LR3=C:/Projects/ReST-GI/results/coflo140a/from69/scene_lr3_local/scene_local.xml PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb COFLO158_PATHS=2; cd /c/Projects/ReST-GI; W=C:/Projects/ReST-GI/results/spaceship/three/foot; R=C:/Projects/ReST-GI_wt158f
for w in "$@"; do L=results/spaceship/three/foot/winding_$w.log
  if [ $w = dining ]; then COFLO152_PATH=$R COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz bash results/coflo150a/dining.sh -t 110 $R $L C:/Projects/ReST-GI/results/coflo155a/on_path.py $W/winding.py dining
  else PYTHONPATH=$R bash results/coflo150a/gpu.sh -t 160 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 $W/winding.py $w > $L 2>&1 < /dev/null; fi
  grep "point\|bare\|Error" $L | cut -c1-420; done
