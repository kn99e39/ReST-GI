#!/bin/bash
# WL119B (D01B) pre-freeze full-budget timing probes (development; not evidence): one unit of every expensive job kind at the frozen
# budget, sequentially on an otherwise idle GPU, with wall time and peak GPU memory. Inputs that a unit needs from earlier stages are
# copied from a completed development root (DEVROOT; reduced-scale data, which does not change the unit's cost); units that produce
# what a later unit reads (srcan -> ridge / collide, fit -> ecam, gtablecfg -> dval) run at the full budget first.
#   bash probe_b.sh PROBEROOT DEVROOT
set -E -o pipefail
R=$1; DEV=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$R"/A "$R"/B "$R"/C "$R"/D "$R"/E
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
cp -n "$DEV"/A/masks_*.npz "$R/A/"
cp -n "$DEV"/E/state_*.npz "$R/E/" 2>/dev/null || true
cp -n "$DEV"/C/*.npz "$R/C/"            # npz only: the json completion markers are not copied (every probed unit runs)
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 D01_LOOP_RECORD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$R/probe.log
run() {   # run NAME CMD...: wall time + peak GPU memory (nvidia-smi sampled every 2 s)
  local name=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$R/mem_$name.txt" 2>/dev/null &
  local mon=$!
  local t0=$(date +%s.%N)
  if "$@" > "$R/out_$name.txt" 2>&1; then rc=0; else rc=$?; fi
  local t1=$(date +%s.%N)
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$name rc=$rc s=$(echo "$t1 - $t0" | bc) peak_mib=$(sort -n "$R/mem_$name.txt" | tail -1)" >> "$LOG"
}
echo "START $(date '+%F %T') commit=$(cat ../../COMMIT 2>/dev/null || echo none)" >> "$LOG"
# Stage A
run ref_LZ_VTL_path   $PY stageA_b.py "$R" ref LZ VTL path 0 32768
run ref_S105_V0_path  $PY stageA_b.py "$R" ref S105 V0 path 0 32768
run ref_LZ_V0_ptracer $PY stageA_b.py "$R" ref LZ V0 ptracer 0 32768
run dec_S105_V0       $PY stageA_b.py "$R" dec S105 V0 0 2048
run dec_LZ_VCL        $PY stageA_b.py "$R" dec LZ VCL 0 1024
run deploy_S_V0_16    $PY stageA_b.py "$R" deploy S V0 16 16
run photons_LZ        $PY stageA_b.py "$R" photons LZ 0 67108864
run analytic_LZ       $PY lens_analytic_b.py "$R/B/analytic_LZ_ior1.5.json" --pose LZ --ior 1.5 --n 16777216 --reps 4
# Stage C (srcan first: ridge / collide read its dictionaries)
run srcan_sph_L1      $PY srcan_b.py "$R" sph 1
run srcan_lens_L1     $PY srcan_b.py "$R" lens 1
run f2_sph            $PY f2_b.py "$R"
run ridge_sph         $PY infofloor_b.py "$R" sph ridge
run ridge_lens        $PY infofloor_b.py "$R" lens ridge
run collide_sph       $PY infofloor_b.py "$R" sph collide
run collide_lens      $PY infofloor_b.py "$R" lens collide
run colv_one_light    $PY -c "import sys; sys.path.insert(0, '.'); sys.path.insert(1, '../ecro_d01'); from pathlib import Path; import stageC_b as S; f, s = S.single_light_measure(Path('$R'), 'sph', S.dict_lights('sph')[5], 4, 1191479990); print(f.shape, s.shape)"
# Stage D (both probe seeds of S_V0: n_eff of the gated ROIs at the frozen budget; one validation unit)
run table_LZ          $PY stageD_b.py "$R" table LZ coarse 1 0 65536 16384
run probe_S_V0        $PY stageD_b.py "$R" probe S_V0 0 512
run probe_S_V0_s1     $PY stageD_b.py "$R" probe S_V0 1 512
run neff_S_V0         $PY dev_neff_b.py "$R" S_V0 "$R/neff_S_V0.json"
run gtab_l128_r0      $PY stageD_b.py "$R" gtablecfg 128 4 4 0 4096
run gtab_l128_r1      $PY stageD_b.py "$R" gtablecfg 128 4 4 1 4096
run dval_l128_ZC      $PY stageD_b.py "$R" dval 128 ZC 4 4 0 512
# Stage E
run fit_S_full_20k    $PY fit_b.py "$R" fit S full 1 20000
run fit_S_orc1a_20k   $PY fit_b.py "$R" fit S orc1a 1 20000
run ecam_one          $PY stageD_b.py "$R" ecam S_full_s1_k20 128 ZC 0 512
run f2o_coarse        $PY eprep_b.py "$R" f2o coarse 0
run r2o_coarse        $PY eprep_b.py "$R" r2o coarse 0
# Stage B camera-check calibration at the frozen budget (both seeds, 4 photon replicas)
run dec_LZ_VCL_s1     $PY stageA_b.py "$R" dec LZ VCL 1 1024
for k in 1 2 3; do run photons_LZ_s$k $PY stageA_b.py "$R" photons LZ $k 67108864; done
run camcheck_LZ       $PY -c "import sys, json; sys.argv = ['x']; sys.path.insert(0, '.'); sys.path.insert(1, '../ecro_d01'); from pathlib import Path; import analyzeB_b as AB; print(json.dumps(AB.camera_check(Path('$R'), 'LZ')))"
echo "END $(date '+%F %T')" >> "$LOG"
touch "$R/PROBEDONE"
