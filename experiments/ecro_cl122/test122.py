"""WL122 focused contract tests (Stage A). Writes a JSON report; every test has a numeric criterion.
  python test122.py <out json>
T1 constant-basis equivalence: op122 with d = 0 reproduces WL121's cell table G (same seed and chunking) on the applied field.
T2 zero input -> zero output; source superposition (encode and apply are linear).
T3 projection / readout correctness: canonical coordinates invert the cell sampler; the basis is orthonormal (Gauss-Legendre);
   paint reproduces a known polynomial field; the continuous disk readout agrees with the histogram field on a smooth field.
T4 projection exactness in expectation: for a source whose per-cell density is cos x a polynomial of degree <= din in s, T c
   equals the exact transport of the same rays in expectation (independent construction and source samples); top-20 level-2 room
   cells and the total. (A first version compared against a practical source, which measures representation error, not the
   contract; replaced before any evidence.)
T5 energy accounting: total reconstructed flux = sum_j b_j0 cs (higher moments integrate to zero) and, for a dense source, the
   operator's transported flux agrees with the exact transport of the same rays.
T6 source-independent, deterministic state: two constructions with one seed are bitwise equal; applying sources leaves the operator
   bytes unchanged."""
import hashlib, json, math, sys
import numpy as np
import torch
import op122 as P
import eval121 as E, layout121 as LY, rep121 as R, geom121 as G
from geom121 import dot
from geom121 import DEV, DT


def h_op(op):
    m = hashlib.sha256()
    for t in (op.rows, op.cols, op.blocks):
        m.update(t.cpu().numpy().tobytes())
    return m.hexdigest()


def chunk_for(Mc, lev=8):
    return max(1, min((1 << 19) // Mc, (1 << 24) // R.n_room_cells(lev)))


def main(outp):
    out = {}
    light = E.lights('dev')[0]
    for obj in ('S', 'LZ', 'O'):
        shape, c, kind, levels, prim = E.OBJECTS[obj]
        lv = levels[0]
        lay = LY.ObjectLayout(shape, c, lv)
        body = E.body_of(obj)
        Mc = 64 if kind == 'diel' else 512
        seed = E.seed121('test', f'{obj}/122', 0)
        # T1
        ops, _ = P.construct(body, lay, Mc, seed, [(0, 0, 1), (0, 0, 8), (2, 2, 4)], cell_chunk=chunk_for(Mc))
        con = R.construct(body, lay, Mc, seed, levels=(1, 8), want_C=False)
        src = R.source_practical(lay, light, E.seed121('src', f'{obj}/test122', 0))
        phi = R.bin_source(lay, src)
        t1 = 0.0
        for lev in (1, 8):
            ha = P.paint(P.apply(ops[(0, 0, lev)], P.encode(lay, src, 0)), lev, 0)
            hb = R.apply_G(con['G'][lev], phi, lev)
            t1 = max(t1, float((ha - hb).abs().max() / hb.abs().max()))
        out[f'T1_{obj}_constant_basis'] = {'ok': t1 <= 1e-6, 'max_rel': t1}
        # T2
        op = ops[(2, 2, 4)]
        z = P.apply(op, torch.zeros(lay.NCELL, op.M, dtype=DT, device=DEV))
        n = src['phi'].shape[0] // 2
        s1 = {k: (v[:n] if torch.is_tensor(v) else v) for k, v in src.items()}
        s2 = {k: (v[n:] if torch.is_tensor(v) else v) for k, v in src.items()}
        c12 = P.encode(lay, src, 2); c1 = P.encode(lay, s1, 2); c2 = P.encode(lay, s2, 2)
        enc = float((c12 - c1 - c2).abs().max() / c12.abs().max())
        b12, b1, b2 = P.apply(op, c12), P.apply(op, c1), P.apply(op, c2)
        app = float((b12 - b1 - b2).abs().max() / b12.abs().max())
        out[f'T2_{obj}_zero_superposition'] = {'ok': float(z.abs().max()) == 0.0 and enc <= 1e-10 and app <= 1e-6,
                                              'zero_max': float(z.abs().max()), 'encode_rel': enc, 'apply_rel': app}
        # T3a canonical inversion
        g = R.gen(seed + 1)
        cell = torch.randint(0, lay.NCELL, (100000,), generator=g, device=DEV)
        pid = torch.div(cell, lay.NB, rounding_mode='floor'); bn = cell % lay.NB
        u = torch.rand((cell.shape[0], 4), generator=g, dtype=DT, device=DEV)
        p, nn, face = lay.patch_point(pid, u[:, 0], u[:, 1]); om = lay.bin_dir(pid, bn, u[:, 2], u[:, 3])
        pid2 = lay.locate(p, face); bn2 = lay.bin_of(pid2, om)
        s = P.canon_in(lay, pid2, bn2, p, om)
        cm = float((pid2 * lay.NB + bn2 == cell).double().mean()); ds = float((s - u).abs().max())
        out[f'T3_{obj}_canonical'] = {'ok': cm == 1.0 and ds <= 1e-9, 'cell_match': cm, 'max_ds': ds}
        # T4 projection exactness in expectation: for a source whose per-cell density is cos x (a polynomial of degree <= din in s),
        # E[T c] equals the exact transport of that source. Independent construction (4 M4 / cell) and source samples (M4 / cell).
        M4 = 256 if kind == 'diel' else 8192                                    # T4 sample count (noise below the criterion)
        opA, _ = P.construct(body, lay, 4 * M4, seed + 2, [(0, 0, 2), (2, 2, 2)])
        g = R.gen(seed + 3)
        a_cell = 0.5 + torch.rand(lay.NCELL, generator=g, dtype=DT, device=DEV)
        cell = torch.arange(lay.NCELL, device=DEV).repeat_interleave(M4)
        pid = torch.div(cell, lay.NB, rounding_mode='floor'); bn = cell % lay.NB
        u = torch.rand((cell.shape[0], 4), generator=g, dtype=DT, device=DEV)
        p, nn, face = lay.patch_point(pid, u[:, 0], u[:, 1]); om = lay.bin_dir(pid, bn, u[:, 2], u[:, 3])
        w = torch.clamp(dot(om, nn), min=0.0)
        mod = 1 + 0.4 * P.leg1(u[:, 0], 1) / math.sqrt(3) + 0.3 * P.leg1(u[:, 2], 2) / math.sqrt(5) + 0.3 * (2 * u[:, 1] - 1) * (2 * u[:, 3] - 1)
        phi = w * a_cell[cell] * mod / M4
        srcT = {'p': p, 'face': face, 'om': om, 'phi': phi}
        f0 = torch.zeros(R.n_room_cells(2), dtype=DT, device=DEV)
        for b_, o, wd, tau in G.object_exits(body, p, face, -om, g):
            fc, uu, vv, _ = G.room_hit(o, wd, None)
            ok = fc >= 0
            f0.index_add_(0, R.room_cell(fc[ok], uu[ok], vv[ok], 2), (phi * tau)[ok])
        top = torch.argsort(f0, descending=True)[:20]
        r4 = {}
        for k in ((2, 2, 2), (0, 0, 2)):
            bT = P.apply(opA[k], P.encode(lay, srcT, k[0]))
            r4[str(k)] = (float((bT[top, 0] * G.LEVELS[2] - f0[top]).abs().sum() / f0[top].sum()), float(bT[:, 0].sum() * G.LEVELS[2] / f0.sum()))
        rel, tot = r4[str((2, 2, 2))]
        out[f'T4_{obj}_projection_exact_in_expectation'] = {'ok': rel <= 0.05 and abs(tot - 1) <= 0.02, 'top20_rel_l1': rel, 'total_ratio': tot,
                                                            'd0_control (biased; descriptive)': r4[str((0, 0, 2))]}
        bT = P.apply(opA[(2, 2, 2)], P.encode(lay, src, 2))
        # T5 energy: painted histogram flux = sum b0 cs
        hp = P.paint(bT, 2, 2)
        e5 = abs(float(hp.sum()) / float(bT[:, 0].sum() * G.LEVELS[2]) - 1)
        out[f'T5_{obj}_energy'] = {'ok': e5 <= 1e-9, 'paint_vs_b0': e5, 'neg': P.neg_stats(hp)}
        # T6 determinism and unchanged state
        ops2, _ = P.construct(body, lay, Mc, seed, [(0, 0, 1), (0, 0, 8), (2, 2, 4)], cell_chunk=chunk_for(Mc))
        h1 = h_op(ops[(2, 2, 4)]); h2 = h_op(ops2[(2, 2, 4)])
        _ = P.apply(ops[(2, 2, 4)], c12)
        h3 = h_op(ops[(2, 2, 4)])
        out[f'T6_{obj}_deterministic_unchanged'] = {'ok': h1 == h2 == h3, 'h': h1[:16]}
        del ops, ops2, con, opA
        torch.cuda.empty_cache()
    # T3b basis orthonormality (Gauss-Legendre tensor rule, exact for degree <= 4 per axis)
    x, w = np.polynomial.legendre.leggauss(4)
    x = (x + 1) / 2; w = w / 2
    grid = np.stack(np.meshgrid(*[x] * 4, indexing='ij'), -1).reshape(-1, 4)
    ww = np.prod(np.stack(np.meshgrid(*[w] * 4, indexing='ij'), -1).reshape(-1, 4), 1)
    B = P.basis(torch.as_tensor(grid, dtype=DT, device=DEV), 2)
    Gm = (B * torch.as_tensor(ww, dtype=DT, device=DEV)[:, None]).T @ B
    orth = float((Gm - torch.eye(Gm.shape[0], dtype=DT, device=DEV)).abs().max())
    out['T3_basis_orthonormal'] = {'ok': orth <= 1e-12, 'max_dev': orth}
    # T3c paint / readout of a known quadratic field at level 4
    lev, d = 4, 2
    NR = R.n_room_cells(lev)
    gg = R.gen(99)
    b = torch.rand((NR, 6), generator=gg, dtype=DT, device=DEV) * torch.as_tensor([1, .3, .3, .1, .1, .1], dtype=DT, device=DEV)
    h = P.paint(b, lev, d)
    rc, tl = P._bin_geometry(lev)
    expect = (b[rc] * (P.basis_avg(tl, 2, G.HB / G.LEVELS[lev]) / G.LEVELS[lev])).sum(1) * G.HB ** 2
    pe = float((h - expect).abs().max() / expect.abs().max())
    fld = R.field(h)
    q = E.queries('S', 'ceiling', light, 512, 7)
    fr = R.lookup(fld, *q)
    dr = P.disk_readout(b, lev, d, *q)
    rd = float(((fr - dr).abs() / dr.abs().clamp(min=1e-12)).median())
    out['T3_paint_readout'] = {'ok': pe <= 1e-12 and rd <= 0.02, 'paint_rel': pe, 'disk_vs_hist_median_rel': rd}
    out['all_ok'] = all(v['ok'] for k, v in out.items() if isinstance(v, dict) and 'ok' in v)
    with open(outp, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
