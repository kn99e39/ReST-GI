"""WL128 development (non-evidence): camera convention check (Mitsuba AOV vs analytic hits) and a low-spp Stage D decomposition."""
import json, sys, time
import numpy as np
import torch
import scene128 as S
import oracle128 as OR
import render128 as R

name = sys.argv[1]; res = int(sys.argv[2]); spq = int(sys.argv[3]); spn = int(sys.argv[4])
pl = S.placement(name); lt = S.FIX_LIGHT
print('camera check', R.camera_check(pl, lt, 'V0'))
r = OR.run(pl, lt, 1 << 24, seed=4300)
mapsB0 = {'B0': r['maps'].mean(0)}
t0 = time.time(); opt, clsmap, pmap = R.opt_readout(pl, lt, 'V0', res, mapsB0, 16, 256, seed=2); print('opt readout %.1f s' % (time.time() - t0))
t0 = time.time(); Q = R.reference_q(pl, lt, 'V0', res, spq, 11); print('Q %.1f s' % (time.time() - t0))
t0 = time.time(); N = R.native_n(pl, lt, 'V0', res, spn, 12); print('N %.1f s' % (time.time() - t0))
OPT = opt['B0'].sum((0, 1))
recv = clsmap[..., 2] > 0.99
roi = recv & (OPT.sum(-1) > 0.2 * (N[..., 3, :].sum(-1) + OPT.sum(-1)))
QmN = (Q - N[..., 3, :]).sum(-1)
print('roi px', int(roi.sum()), 'coverage OPT/(Q-N) in roi %.3f' % (OPT.sum(-1)[roi].sum() / QmN[roi].sum()),
      'relL1(N+OPT vs Q) roi %.3f' % (np.abs(N[..., 3, :] + OPT - Q).sum(-1)[roi].sum() / Q.sum(-1)[roi].sum()),
      'relL1(N vs Q) roi %.3f' % (np.abs(N[..., 3, :] - Q).sum(-1)[roi].sum() / Q.sum(-1)[roi].sum()),
      'OPT share of Q in roi %.3f' % (OPT.sum(-1)[roi].sum() / Q.sum(-1)[roi].sum()))
np.savez_compressed(f'../../results/opt128/dev/render_{name}.npz', Q=Q, N=N, OPT=opt['B0'], cls=clsmap, P=pmap)
