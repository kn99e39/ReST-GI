"""Development debugging of the Stage B tests (not evidence): prints a few states' enumerated branches next to the analytic sphere trace
and the reverse-state branches (T3 / T6), and lens sampled-vs-enumerated chains (T1)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import stageB120 as SB  # noqa: E402
import tracer120 as T  # noqa: E402
import jobs120 as J  # noqa: E402
import corr120 as CR  # noqa: E402
import common_d01 as C  # noqa: E402

np.set_printoptions(precision=5, suppress=True, linewidth=200)
root = Path.home() / 'rest_oc120' / 'devdbg'
ctx = T.Ctx120(J.cfg_of('S'), 'V0', 32, root=J.lens_dir(root))
P, W, nn = SB.random_states(ctx, 8, 12345)
e = SB.enum_np(ctx, P, W)
Pn, Wn = SB.np3(P), SB.np3(W)
c = np.asarray(ctx.cfg['object']['c'], float)
o, d, t = SB.sphere_np(c, C.R_SPH, ctx.ior, Pn, Wn)
for i in range(3):
    print('state', i, 'P', Pn[i], '|P-c|', np.linalg.norm(Pn[i] - c), 'W', Wn[i], 'n.W', ((Pn[i] - c) / C.R_SPH) @ Wn[i])
    for b in range(4):
        print('  b', b, 'enum o', e['o'][i, b], 'd', e['d'][i, b], 'tau', e['tau'][i, b])
        print('       ana  o', o[i, b], 'd', d[i, b], 'tau', t[i, b])
# reciprocity on one state / branch
i, b = 0, 1
Q = np.array([e['o'][i, b]]); D = np.array([e['d'][i, b]])
mi, dr, F = CR.mi, CR.dr, CR.F
Qm = mi.Point3f(*[F(Q[:, k]) for k in range(3)]); Dm = mi.Vector3f(*[F(D[:, k]) for k in range(3)])
si = ctx.scene.ray_intersect(mi.Ray3f(Qm + Dm * 2e-3, -Dm))
print('reverse surface point', SB.np3(si.p), 'valid', bool(np.asarray(si.is_valid())[0]))
r = SB.enum_np(ctx, si.p, Dm)
print('reverse ok', r['ok'], 'target P', Pn[i], 'W', Wn[i])
for bb in range(4):
    print('  rb', bb, 'o', r['o'][0, bb], 'd', r['d'][0, bb], 'tau', r['tau'][0, bb])
# lens T1: sampled vs enumerated
ctxl = T.Ctx120(J.cfg_of('LZ'), 'V0', 32, root=J.lens_dir(root))
P, W, _ = SB.random_states(ctxl, 64, 777)
e = SB.enum_np(ctxl, P, W)
s = SB.sampled_chains(ctxl, P, W, 256, 778)
bad = 0
for i in range(64):
    for j in range(256):
        bj = s['br'][i, j]
        if bj < 0:
            continue
        do = np.abs(s['o'][i, j] - e['o'][i, bj]).max()
        if do > 1e-3 and bad < 6:
            bad += 1
            print('lens mismatch state', i, 'branch', bj, 'sampled o', s['o'][i, j], 'enum o', e['o'][i, bj], 'tau', e['tau'][i, bj],
                  'enum taus', e['tau'][i, :6])
print('lens mismatches shown', bad)
import os
os._exit(0)
