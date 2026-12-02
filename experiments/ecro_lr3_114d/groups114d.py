"""WL114D step 0 (CPU): rebuild the LR3 sofa-crease pixel groups from the frozen WL114C maps.

Definition (fixed during the 2026-12-02 inspection, before any WL114D measurement):
  residual r = oracle_F - ref65_gi (RGB mean); crease s = r below its 0.5th percentile, inside rows 140:260, cols 80:500.
  group 1 = crease pixels with y < 225 (vertical cushion gap), group 3 = crease pixels with y >= 225 (seat crease line),
  group 2 = ring 4..10 px (Euclidean distance from s) inside the same box, excluding s.
    python groups114d.py REPO OUT_NPY
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
mp = np.load(repo / 'results' / 'ecro_lr3_114c' / 'analysis' / 'wl114c_maps.npz')
r = (mp['oracle_F'] - mp['ref65_gi']).mean(-1)
box = np.zeros(r.shape, bool); box[140:260, 80:500] = True
s = (r < np.percentile(r, 0.5)) & box
dd = nd.distance_transform_edt(~s)
grp = np.zeros(r.shape, np.int8)
grp[(dd >= 4) & (dd <= 10) & box] = 2
ys, xs = np.nonzero(s)
grp[ys, xs] = np.where(ys < 225, 1, 3)
np.save(out, grp)
print({g: int((grp == g).sum()) for g in (1, 2, 3)}, out)
