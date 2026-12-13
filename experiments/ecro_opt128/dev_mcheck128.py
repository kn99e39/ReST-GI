"""WL128 development (non-evidence): oracle vs Mitsuba light tracer, family flux and multiscale rel L1 (dev light / dev seeds)."""
import json, sys, time
import numpy as np
import torch
import scene128 as S
import oracle128 as OR
import mitsuba_check128 as MC

n_or = int(sys.argv[1]); n_mi = int(sys.argv[2])
names = sys.argv[3].split(',')
lt = S.FIX_LIGHT
for name in names:
    pl = S.placement(name)
    a = OR.run(pl, lt, n_or, seed=4100)
    b = MC.run(pl, lt, n_mi, seed=4200)
    ma = a['maps'][:, :S.NFAM]; mb = b['maps']
    fa = ma.sum((0, 2)).cpu().numpy(); fb = mb.sum((0, 2)).cpu().numpy()
    row = {'oracle_s': a['seconds'], 'mitsuba_s': b['seconds'], 'fam_rel': ((fb - fa) / fa).round(4).tolist(),
           'fam_share': (fa / fa.sum(0)).round(4)[:, 1].tolist(), 'tot_rel': float(fb.sum() / fa.sum() - 1)}
    for cm in (1.5625, 3.125, 6.25, 25.0):
        s = S.scale_factor(cm)
        A = [S.flat_pool(ma[h].sum(0), s) for h in range(2)]; Bm = [S.flat_pool(mb[h].sum(0), s) for h in range(2)]
        Am = (A[0] + A[1]); Bmm = (Bm[0] + Bm[1])
        row[f'L1_{cm}'] = round(S.rel_l1(Bmm, Am), 4)
        row[f'noiseA_{cm}'] = round(S.rel_l1(A[0], A[1]) / 2, 4)
        row[f'noiseB_{cm}'] = round(S.rel_l1(Bm[0], Bm[1]) / 2, 4)
    print(name, json.dumps(row), flush=True)
