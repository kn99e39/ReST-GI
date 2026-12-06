"""Development debugging (not evidence): worst T6 reciprocity case on the sphere and worst T1 lens chain mismatch."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import stageB120 as SB, tracer120 as T, jobs120 as J, corr120 as CR  # noqa
np.set_printoptions(precision=5, suppress=True, linewidth=220)
mi, dr, F = CR.mi, CR.dr, CR.F
root = Path.home() / 'rest_oc120' / 'devdbg'
ctx = T.Ctx120(J.cfg_of('S'), 'V0', 32, root=J.lens_dir(root))
P, W, nn = SB.random_states(ctx, 1024, 4242)
e = SB.enum_np(ctx, P, W); Pn, Wn, Nn = SB.np3(P), SB.np3(W), SB.np3(nn)
worst = (0, None)
for b in range(e['nb']):
    sel = np.nonzero(e['ok'] & (e['tau'][:, b] >= 1e-3))[0]
    if not len(sel):
        continue
    Q = mi.Point3f(*[F(e['o'][sel, b, k]) for k in range(3)]); D = mi.Vector3f(*[F(e['d'][sel, b, k]) for k in range(3)])
    si = ctx.scene.ray_intersect(mi.Ray3f(Q + D * 2e-3, -D))
    Qs = dr.select(si.is_valid() & dr.eq(si.shape, ctx.obj), si.p, Q)
    r = SB.enum_np(ctx, Qs, D)
    for jj, i in enumerate(sel):
        if not r['ok'][jj]:
            continue
        dist = np.linalg.norm(r['o'][jj] - Pn[i], axis=1) + SB.ang(r['d'][jj], Wn[i])
        bb = int(np.argmin(dist + (r['tau'][jj] <= 0) * 10))
        dt = abs(r['tau'][jj][bb] - e['tau'][i, b])
        if dt > worst[0]:
            worst = (dt, (i, b, bb, dist[bb], e['tau'][i, b], r['tau'][jj][bb], float(Nn[i] @ Wn[i]), float(-(SB.np3(Qs)[jj] - np.asarray(ctx.cfg['object']['c'])) @ e['d'][i, b] / 0.3)))
print('worst T6 tau dev', worst[0], '(state, branch, reverse branch, ray dist, tau, tau_rev, n.W, n.D at Q)', worst[1])
ctxl = T.Ctx120(J.cfg_of('LZ'), 'V0', 32, root=J.lens_dir(root))
P, W, _ = SB.random_states(ctxl, 256, 999)
e = SB.enum_np(ctxl, P, W)
s = SB.sampled_chains(ctxl, P, W, 1024, 1000)
cnt = {}
for i in range(256):
    for j in range(1024):
        bj = s['br'][i, j]
        if bj < 0 or bj >= e['nb']:
            continue
        do = np.abs(s['o'][i, j] - e['o'][i, bj]).max()
        if do > 1e-3:
            cnt[bj] = cnt.get(bj, 0) + 1
print('lens chains with exit mismatch > 1 mm by branch index', dict(sorted(cnt.items())), 'of', int((s['br'] >= 0).sum()))
hist_e = (e['tau'] * e['ok'][:, None]).sum(0) / max(e['ok'].sum(), 1)
hist_s = np.array([(s['br'] == b).sum() for b in range(e['nb'])]) / max((s['br'] >= 0).sum(), 1)
print('sampled chains beyond KMAX', int((s['br'] >= e['nb']).sum()), 'enum resid mean', float(e['resid'][e['ok']].mean()))
print('exit-mismatch chains per state (top)', sorted([(int(((np.abs(s['o'][i][s['br'][i]>=0] - e['o'][i][np.clip(s['br'][i][s['br'][i]>=0],0,e['nb']-1)]).max(1))>1e-3).sum()), i) for i in range(256)], reverse=True)[:5])
print('aggregate branch mass enum', hist_e[:12]); print('aggregate branch freq samp', hist_s[:12])
import os
os._exit(0)
