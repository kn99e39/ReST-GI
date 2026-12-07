"""WL118B auxiliary table for train114c instrumentation (reduced prep114c; no effect on the optimisation):
  sd[n, d]  structurally dark under the training evidence: full-depth target (f2 + fhF, RGB summed) is 0 for every training light
            (prep114c also required the scene-light oracle; there is no BMW oracle field, so this set is the training-only superset);
  group[n]  region of the patch by object name (car paint, floor, tyres, interior, glass, light panel, other).
  python prep118b.py DATA_ROOT OUT_NPZ
"""
import json, sys
from pathlib import Path
import numpy as np

GROUPS = {'paint': ('carShell__',), 'floor': ('Floor__',), 'tyres': ('TireRubber__', 'TireRim__'), 'interior': ('Interior__', 'Platform__'),
          'glass': ('Window__', 'lightsGlass__', 'lightsInterior2__', 'lightsLid__'), 'light': ('Light__',)}

root, out = Path(sys.argv[1]), Path(sys.argv[2])
g = np.load(root / 'geometry.npz'); N = len(g['pmat'])
anypos = np.zeros((N, 64), bool)
for p in sorted((root / 'train').glob('g*.npz')):
    z = np.load(p); anypos |= ((z['f2'] + z['fhF']).sum(-1) > 0).any(0)
names = [o['object'] for o in json.loads((root / 'geometry.json').read_text())['objects_spec']]
gnames = list(GROUPS) + ['other']
og = np.array([next((i for i, (k, pre) in enumerate(GROUPS.items()) if n.startswith(pre)), len(GROUPS)) for n in names])
group = og[g['pobj']]
np.savez_compressed(out, sd=~anypos, group=group.astype(np.int64), gnames=json.dumps(gnames))
print('N', N, 'sd frac', float((~anypos).mean()), {gn: int((group == i).sum()) for i, gn in enumerate(gnames)})
