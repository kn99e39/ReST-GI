"""WL121 development summary (not a decision input): pooled debiased errors per arm and ROI over the light files in a directory."""
import glob, sys
from collections import defaultdict
import numpy as np
import eval121 as E

d, obj, split = sys.argv[1], sys.argv[2], sys.argv[3]
files = sorted(glob.glob(f'{d}/{obj}_{split}_*.npz'))
parts = defaultdict(list)
noise = defaultdict(list)
for fn in files:
    z = np.load(fn)
    keys = sorted({k.rsplit('/', 1)[0] for k in z.files if k.endswith('/A')})
    for k in keys:
        arm, roi = k.split('/', 1)
        ra, rb = z[f'REF/{roi}/A'], z[f'REF/{roi}/B']
        e, num, den, vr, va = E.debiased((z[f'{k}/A'], z[f'{k}/B']), (ra, rb))
        parts[(roi, arm)].append((num, den, vr, va))
rois = sorted({r for r, a in parts})
arms = sorted({a for r, a in parts})
print('files', len(files))
for roi in rois:
    p = parts[(roi, 'REF')]
    ref_noise = (sum(x[2] for x in p) / sum(x[1] for x in p)) ** 0.5
    print(f'== {roi}  ref noise {ref_noise:.4f}')
    for arm in arms:
        if (roi, arm) in parts and arm != 'REF':
            pp = parts[(roi, arm)]
            an = (sum(x[3] for x in pp) / sum(x[1] for x in pp)) ** 0.5
            print(f'   {arm:14s} {E.stats_from_parts(pp):.4f}   (arm noise {an:.4f})')
