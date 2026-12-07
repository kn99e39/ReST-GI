"""WL121 development smoke (not used by the chain): one object, one light, small budgets; prints errors on floor ROIs and timings."""
import math, sys, time
import numpy as np
import torch
import geom121 as G
import layout121 as LY
import rep121 as R
from geom121 import DT, DEV, t3

C = G.C


def rel_err(a, rA, rB):
    r = 0.5 * (rA + rB); vr = ((rA - rB) ** 2).sum() / 4
    num = ((a - r) ** 2).sum() - vr
    return float(torch.sqrt(torch.clamp(num, min=0) / (r ** 2).sum())), float(torch.sqrt(vr / (r ** 2).sum()))


def main(obj='S', level='E', M=1024, nref=1 << 20, light=None):
    light = light or C.FIX_LIGHT
    if obj in ('S', 'O'):
        body = G.sphere_body(C.FIX_SPHERE_C, 'diel' if obj == 'S' else 'opaque'); shape, c = 'sphere', C.FIX_SPHERE_C
    else:
        body = G.lens_body(G.LB.LENS_C); shape, c = 'lens', G.LB.LENS_C
    lay = LY.ObjectLayout(shape, c, level)
    t0 = time.time()
    hA = R.ref_hist(body, lay, light, nref, 11); hB = R.ref_hist(body, lay, light, nref, 12)
    print('ref', time.time() - t0, float(hA.sum()), float(hB.sum()))
    fA, fB = R.field(hA), R.field(hB)
    t0 = time.time()
    con = R.construct(body, lay, M, 5)
    print('construct', time.time() - t0, {k: int(v[0].numel()) for k, v in con['G'].items()}, {K: int(t['w'].numel()) for K, t in con['C'].items()})
    rt = R.RelTable(con['C'][R.KMIX], lay.NCELL); rt1 = R.RelTable(con['C'][1], lay.NCELL)
    src = R.source_practical(lay, light, 21)
    print('src rays', src['phi'].numel(), 'flux', float(src['phi'].sum()))
    # queries: floor caustic disc and floor near
    k = C.caustic_centre(c, light['pos']) if shape == 'sphere' else np.array([c[0], 0, c[2]])
    g = R.gen(99)
    q = torch.rand((4096, 2), generator=g, dtype=DT, device=DEV)
    rr = 0.15 * torch.sqrt(q[:, 0]); th = 2 * math.pi * q[:, 1]
    u = k[0] + 1.5 + rr * torch.cos(th); v = k[2] + 1.5 + rr * torch.sin(th)
    face = torch.zeros_like(u, dtype=torch.long)
    q2 = torch.rand((4096, 2), generator=g, dtype=DT, device=DEV) * 3.0
    fc4 = torch.full_like(face, 4)
    sets = {'caustic': (face, u, v), 'ceiling': (fc4, q2[:, 0], q2[:, 1])}
    arms = {}
    phi_p = R.bin_source(lay, src)
    for lev in (1, 2, 4, 8):
        arms[f'G{lev}'] = R.field(R.apply_G(con['G'][lev], phi_p, lev))
        arms[f'G*{lev}'] = R.field(R.cell_average(0.5 * (hA + hB), lev))
    t0 = time.time()
    fcs, mean, cov, fl = R.footprints_C(rt, lay, src)
    arms['C'] = R.field(R.splat(fcs, mean, cov, fl, 64, 3))
    arms['C1'] = R.field(R.splat(*R.footprints_C(rt1, lay, src), 64, 6))
    arms['C_b'] = R.field(R.splat(*R.footprints_C(rt, lay, src, binned=True), 64, 4))
    print('C apply', time.time() - t0, fcs.numel())
    if body.kind == 'diel':
        t0 = time.time()
        arms['O'] = R.field(R.splat(*R.footprints_O(body, lay, src), 64, 5))
        print('O apply', time.time() - t0)
    for nm, (f, uu, vv) in sets.items():
        rA, rB = R.lookup(fA, f, uu, vv), R.lookup(fB, f, uu, vv)
        print(nm, 'ref mean', float(rA.mean()), 'noise', rel_err(rA, rA, rB)[1])
        for an, fl_ in arms.items():
            print(f'  {an:6s} {rel_err(R.lookup(fl_, f, uu, vv), rA, rB)[0]:.4f}  mean {float(R.lookup(fl_, f, uu, vv).mean()):.4g}')


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:])
    main(obj=kw.get('obj', 'S'), level=kw.get('level', 'E'), M=int(kw.get('M', 1024)), nref=int(kw.get('nref', 1 << 20)))
