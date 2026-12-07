"""WL122 Stage B contract tests (numeric criteria; written before any Stage B evidence).
  python testb122.py <out json>
TB1 T_rr projection exactness in expectation: a room irradiance field of degree 1 per level-2 cell, transported by T_rr (1,1,2),
    equals an independent Monte-Carlo Lambert transport of that field (top-20 output cells rel L1 <= 0.05; total within 2 %).
TB2 A_rs semantics: object-cell incident moments from A_rs (room level 2, degree 1 -> E cells, degree 1) equal the moments encoded
    (op122.encode) from independent Lambert rays of the same room field that hit S (top-20 cells rel L1 <= 0.08, total within 2 %).
TB3 composition energy accounting (d = 0, level 2): total output flux of SEQ, DIR and the physical reference agree within 3 % (B1
    with the dense object source, B2 with the emitter source).
TB4 zero input -> zero output for every Stage B operator kind; superposition of the generic application.
TB5 determinism: two constructions of T_rr / A_rs / T_D1 / T_D2 with one seed are bitwise equal."""
import hashlib, json, math, sys
import numpy as np
import torch
import op122 as P
import stageb122 as B
import eval121 as E, layout121 as LY, rep121 as R, geom121 as G
from geom121 import DEV, DT

NS = 1 << 23


def h_op(op):
    m = hashlib.sha256()
    for t in (op.rows, op.cols, op.blocks):
        m.update(t.cpu().numpy().tobytes())
    return m.hexdigest()


def field_rays(b, lev, n, g):
    """n room points distributed over the cells in proportion to area, with flux = E(y) dA (degree-1 field b); returns (face, u, v,
    phi)."""
    F, IU, IV = B.room_cells(lev); cs = G.LEVELS[lev]; NRc = F.shape[0]
    cell = torch.randint(0, NRc, (n,), generator=g, device=DEV)
    t = torch.rand((n, 2), generator=g, dtype=DT, device=DEV)
    Ey = (b[cell] * P.basis(t, 1) / cs).sum(1)
    phi = Ey * cs * cs * NRc / n
    return F[cell], (IU[cell].to(DT) + t[:, 0]) * cs, (IV[cell].to(DT) + t[:, 1]) * cs, phi


def main(outp):
    out = {}
    body = E.body_of('S')
    shape, c, kind, levels, prim = E.OBJECTS['S']
    lay = LY.ObjectLayout(shape, c, 'E')
    light = E.lights('dev')[0]
    g = R.gen(B.seedB('test', 'B', 0))
    lev = 2; NRc = R.n_room_cells(lev)
    b = torch.zeros(NRc, 3, dtype=DT, device=DEV)
    b[:, 0] = 1.0 + torch.rand(NRc, generator=g, dtype=DT, device=DEV)
    b[:, 1:] = 0.25 * (torch.rand((NRc, 2), generator=g, dtype=DT, device=DEV) - 0.5) * b[:, :1]
    # TB1
    rr = B.construct_room(body, 'rr', lev, [(1, 1, lev), (0, 0, lev)], NS, B.seedB('test', 'rr', 1))
    bT = B.gapply(rr[(1, 1, lev)], b, NRc)
    f, u, v, phi = field_rays(b, lev, NS, g)
    o, d, wr, _ = B.lambert(body, f, u, v, g, 'miss_S')
    f2, u2, v2, _ = G.room_hit(o, d, None)
    ref = B.encode_room(f2, u2, v2, phi * wr, lev, 1)
    top = torch.argsort(ref[:, 0], descending=True)[:20]
    rel = float((bT[top, 0] - ref[top, 0]).abs().sum() / ref[top, 0].sum()); tot = float(bT[:, 0].sum() / ref[:, 0].sum())
    out['TB1_Trr_exact_in_expectation'] = {'ok': rel <= 0.05 and abs(tot - 1) <= 0.02, 'top20_rel_l1': rel, 'total_ratio': tot}
    # TB2
    ars = B.construct_ars(body, lay, lev, 1, 1, NS, B.seedB('test', 'ars', 2))
    cA = B.gapply(ars, b, lay.NCELL)
    f, u, v, phi = field_rays(b, lev, 4 * NS, g)
    o, d, wr, (hit, tS, fS) = B.lambert(body, f, u, v, g, 'hit_S')
    m = wr > 0
    pS = o[m] + tS[m][:, None] * d[m]
    src = {'p': pS, 'face': torch.zeros_like(f[m]), 'om': -d[m], 'phi': (phi * wr)[m]}
    cE = P.encode(lay, src, 1)
    top = torch.argsort(cE[:, 0], descending=True)[:20]
    rel = float((cA[top, 0] - cE[top, 0]).abs().sum() / cE[top, 0].sum()); tot = float(cA[:, 0].sum() / cE[:, 0].sum())
    out['TB2_Ars_semantics'] = {'ok': rel <= 0.08 and abs(tot - 1) <= 0.02, 'top20_rel_l1': rel, 'total_ratio': tot}
    # TB3 composition energy (d = 0, level 2)
    TS, _ = P.construct(body, lay, 2048, B.seedB('test', 'ts', 3), [(0, 0, lev)])
    TS = TS[(0, 0, lev)]
    d1 = B.construct_d1(body, lay, 2048, B.seedB('test', 'd1', 4), [(0, 0, lev)])[(0, 0, lev)]
    d2 = B.construct_room(body, 'd2', lev, [(0, 0, lev)], NS, B.seedB('test', 'd2', 5))[(0, 0, lev)]
    ars0 = B.construct_ars(body, lay, lev, 0, 0, NS, B.seedB('test', 'ars0', 6))
    srcD = R.source_dense(lay, light, 1 << 20, B.seedB('test', 'srcD', 7))
    x = P.encode(lay, srcD, 0)
    seq1 = float(B.gapply(rr[(0, 0, lev)], B.gapply(TS, x, NRc), NRc)[:, 0].sum() * G.LEVELS[lev])
    dir1 = float(B.gapply(d1, x, NRc)[:, 0].sum() * G.LEVELS[lev])
    ref1 = float(B.ref_b1(body, lay, light, 1 << 22, B.seedB('test', 'refb1', 8)).sum())
    gg = R.gen(B.seedB('test', 'src2', 9))
    o, d, phi = B.emitter_rays(light, 1 << 22, gg)
    f0, u0, v0 = B.direct_room(body, o, d)
    b0 = B.encode_room(f0, u0, v0, phi, lev, 0)
    seq2 = float(B.gapply(TS, B.gapply(ars0, b0, lay.NCELL), NRc)[:, 0].sum() * G.LEVELS[lev])
    dir2 = float(B.gapply(d2, b0, NRc)[:, 0].sum() * G.LEVELS[lev])
    ref2 = float(B.ref_b2(body, light, 1 << 25, B.seedB('test', 'refb2', 10)).sum())
    r = {'B1_seq/ref': seq1 / ref1, 'B1_dir/ref': dir1 / ref1, 'B2_seq/ref': seq2 / ref2, 'B2_dir/ref': dir2 / ref2}
    out['TB3_composition_energy'] = {'ok': all(abs(v - 1) <= 0.03 for v in r.values()), **r}
    # TB4
    zs = [float(B.gapply(op, torch.zeros(nin, op.M, dtype=DT, device=DEV), nout).abs().max()) for op, nin, nout in
          ((rr[(1, 1, lev)], NRc, NRc), (ars, NRc, lay.NCELL), (d1, lay.NCELL, NRc), (d2, NRc, NRc))]
    b2 = torch.rand(b.shape, generator=g, dtype=DT, device=DEV)
    sp = float((B.gapply(ars, b + b2, lay.NCELL) - B.gapply(ars, b, lay.NCELL) - B.gapply(ars, b2, lay.NCELL)).abs().max()
               / B.gapply(ars, b + b2, lay.NCELL).abs().max())
    out['TB4_zero_superposition'] = {'ok': max(zs) == 0.0 and sp <= 1e-6, 'zero_max': max(zs), 'superposition_rel': sp}
    # TB5
    h = {}
    h['rr'] = h_op(B.construct_room(body, 'rr', lev, [(1, 1, lev)], 1 << 20, 11)[(1, 1, lev)]) == h_op(B.construct_room(body, 'rr', lev, [(1, 1, lev)], 1 << 20, 11)[(1, 1, lev)])
    h['d2'] = h_op(B.construct_room(body, 'd2', lev, [(1, 1, lev)], 1 << 20, 12)[(1, 1, lev)]) == h_op(B.construct_room(body, 'd2', lev, [(1, 1, lev)], 1 << 20, 12)[(1, 1, lev)])
    h['ars'] = h_op(B.construct_ars(body, lay, lev, 1, 1, 1 << 20, 13)) == h_op(B.construct_ars(body, lay, lev, 1, 1, 1 << 20, 13))
    h['d1'] = h_op(B.construct_d1(body, lay, 64, 14, [(1, 1, lev)])[(1, 1, lev)]) == h_op(B.construct_d1(body, lay, 64, 14, [(1, 1, lev)])[(1, 1, lev)])
    out['TB5_deterministic'] = {'ok': all(h.values()), **h}
    out['all_ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict))
    with open(outp, 'w') as fo:
        json.dump(out, fo, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
