#!/bin/bash
# fhd8.sh: as fhd.sh, with 8 samples
cd /c/Projects/NRC_Scenes/Scenes; O=C:/Projects/NRC_Scenes/Scenes/runs; P=C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; C=C:/Projects/ReST-GI/results/coflo150a/capped.py; L=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; export PYTHONUTF8=1; A=""; n=8
(cd /c/Projects/NRC_Scenes/Bin/x64; bash $L -t 120 ./DiningBench.exe --scene C:/Projects/NRC_Scenes/Assets/Media/Spaceship --width 1920 --height 1080 --poses $O/move_warm.txt --out $O/fhd_nrcB_$n --mode nrc --spp $n --vertices 16 --save 96,112,128 --iterations 4 --threshold 0.01 --radiance 1 > $O/fhd_nrcB_$n.log 2>&1 < /dev/null)
(cd /c/Projects/NRC_Scenes/Bin/x64; bash $L -t 120 ./DiningBench.exe --scene C:/Projects/NRC_Scenes/Assets/Media/Spaceship --width 1920 --height 1080 --poses $O/move_warm.txt --out $O/fhd_ref_$n --mode ref --passes 1 --spp $n --vertices 16 --save 96,112,128 > $O/fhd_ref_$n.log 2>&1 < /dev/null)
for m in nrcB ref; do for k in 0 16 32; do A="$A $m$n=runs/fhd_${m}_$n/$(printf frame_%05d.f32 $((96 + k)))@$k"; done; done
bash $L -t 170 $P $C 30 denoise_fhd.py spaceship runs/move.txt runs/fhd_denoised_8.npz $A > runs/fhd_denoised_8.log 2>&1 < /dev/null; tail -n 2 runs/fhd_denoised_8.log | cut -c1-200; date
