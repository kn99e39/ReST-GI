#!/bin/bash
# WL139B Stage E on LabServer69: sss:2 pose A (Phase D configuration index 1), arms C0, C1, C2 plus the physical b6
# state read with the same camera records. Smoke (half 0, small budget) -> numeric gate -> Phase D budget, both halves
# -> contact ROI. Detached.
set -E
R=$HOME/rest_coflo139a/repo
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
O=$R/results/coflo139b/stageE
S=$R/results/coflo139b/stageE_smoke
mkdir -p $O $S
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > $O/gpu.csv 2>&1 &
GPUPID=$!
trap 'kill $GPUPID 2>/dev/null' EXIT
cd $R/experiments/coflo139b
echo "start $(date +%T)" > $O/chain.status
PYTHONUTF8=1 $PY compose139b.py $S view=sss:2 halves=0 arms=C0,C1,C2 launches=2 packets=262144 spp=4 b6=1 > $S/run.log 2>&1 \
  || { echo "fail smoke $(date +%T)" >> $O/chain.status; exit 1; }
PYTHONUTF8=1 $PY - $S >> $S/run.log 2>&1 <<'PY' || { echo "fail gate $(date +%T)" >> $O/chain.status; exit 1; }
import sys, json, numpy as np
z = np.load(sys.argv[1] + "/reads_sss_2_h0.npz"); r = json.load(open(sys.argv[1] + "/record_sss_2_h0.json"))
need = [f"{a}|{s}|{w}" for a in ("C0", "C1", "C2") for s in ("q", "single", "explicit", "learned") for w in ("x1", "x2", "x2m")]
miss = [k for k in need + ["phys|b6|x1"] if k not in z.files]
bad = [k for k in z.files if not np.isfinite(z[k]).all()]
b6 = float(z["phys|b6|x1"].sum()); ops = sorted({c["op"] for c in r["calls"]}); n = len(r["calls"])
print(json.dumps(dict(missing=miss, nonfinite=bad, b6_sum=b6, ops=ops, calls=n)))
assert not miss and not bad and b6 > 0 and n == 15, "gate"
PY
echo "smoke ok $(date +%T)" >> $O/chain.status
for h in 0 1; do
  echo "half $h $(date +%T)" >> $O/chain.status
  PYTHONUTF8=1 $PY compose139b.py $O view=sss:2 halves=$h arms=C0,C1,C2 b6=1 >> $O/run.log 2>&1 \
    || { echo "fail half $h $(date +%T)" >> $O/chain.status; exit 1; }
done
PYTHONUTF8=1 $PY rois139b.py $O view=sss:2 > $O/rois.log 2>&1 && echo "rois done $(date +%T)" >> $O/chain.status \
  || echo "rois fail $(date +%T)" >> $O/chain.status
echo "exit 0 $(date +%T)" >> $O/chain.status
