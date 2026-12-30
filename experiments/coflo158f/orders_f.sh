#!/bin/bash
# orders_f.sh SCENE..: orders_fine.py on the code of wt158f; its images into <scene>/orders_158f.npz
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI_wt158f COFLO158_PATHS=2; O=results/spaceship/three
sed 's#"orders.npz"#"orders_158f.npz"#' $O/orders_fine.py > $O/orders_158f.py
for n in "$@"; do L=$O/orders_158f_$n.log; bash results/coflo150a/gpu.sh -t 300 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/$O/orders_158f.py $n > $L 2>&1 < /dev/null; echo "exit $?" >> $L; grep "every\|first orders\|frame in\|Error\|exit" $L | cut -c1-420; done
