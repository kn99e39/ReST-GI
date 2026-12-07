"""WL123 focused tests (GPU; training light of the C2 set and the lens fixture; no evidence). python test123.py ROOT -> prints PASS / FAIL
per test and writes ROOT/A/tests.json.
  T1 encoding    tracer123.Ctx.slot equals the object branch of tracer_b.Ctx._lookup (index minus the room rows) for random object points
                 and directions at every encoding (sphere and lens)
  T2 furnace     binned walk with G_R = 1, G_S = 0: every class-2 probe lane scores its read throughput (exit semantics; smooth glass is
                 lossless), sphere and lens
  T3 linearity   incident tables scale exactly with the light radiance (same seed); the binned probe is linear in the table
                 (B(2 G1 + 3 G2) = 2 B(G1) + 3 B(G2) - 4 B(0) with common random numbers: affine, B(0) = the contributions
                 before the first object visit)
  T4 energy      sum over slots of G_S W per cell = the direct irradiance of the ECRO source() recipe with 1024 points per cell (total within
                 3 %); the cos-weighted slot measure sums to pi per cell (within 1 %)
  T5 output      the exact-input probes (pt, SA level 1 m 1, pt1, S1) equal tracer_b.Ctx.probe_reads (unchanged WL119B output
                 contract) to 1e-5 of the image maximum (the only differences are the order of atomic float accumulation)"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tracer123 as T  # noqa: E402
import jobs123 as J  # noqa: E402
import common_d01 as C  # noqa: E402
mi, dr, F, U, B_ = T.mi, T.dr, T.F, T.U, T.B_


def ctx_of(root, wl, view='V0', res=64, scale=1.0):
    cfg = J.wl_cfg(root, wl)
    if scale != 1.0:
        cfg['lights'][0]['L'] = [v * scale for v in cfg['lights'][0]['L']]
    return T.Ctx(cfg, J.view_cam(cfg, view), res, root=J.lens_dir(root)), cfg


def t1_encoding(root):
    out = {}
    for wl in ('S1', 'LZ'):
        ctx, _ = ctx_of(root, wl)
        n = 200000; rs = np.random.default_rng(5)
        cell = U(rs.integers(0, ctx.n_cells(T.FINE), n).astype(np.uint32))
        p, nn, _ = ctx._cell_point(cell, T.FINE, F(rs.random(n).astype(np.float32)), F(rs.random(n).astype(np.float32)))
        w = mi.Frame3f(nn).to_world(mi.warp.square_to_uniform_hemisphere(mi.Point2f(F(rs.random(n).astype(np.float32)), F(rs.random(n).astype(np.float32)))))
        si = ctx.scene.ray_intersect(mi.Ray3f(p + nn * 2e-3, -nn))
        ok = ctx.on_object(si)
        bad = 0; tot = 0
        for e, (l, m) in T.ENC.items():
            idx, pid = ctx._lookup(si, w, {'level': l, 'm': m})
            sl = ctx.slot(si.p, ctx.lens_face(si) if ctx.obj_lens else U(0), w, l, m)
            d = np.asarray(idx).astype(np.int64) - ctx.L.NRECT * C.NB * m - np.asarray(sl).astype(np.int64)
            okh = np.asarray(ok, bool)
            bad += int((d[okh] != 0).sum()); tot += int(okh.sum())
        out[wl] = {'mismatch': bad, 'checked': tot}
    return out, all(v['mismatch'] == 0 and v['checked'] > 0 for v in out.values())


def _reads(ctx, spp=8, nmax=60000):
    o = ctx.camera_b(spp, 4711, record='c12')
    rd = o['reads']; n = len(rd['pix'])
    sel = np.arange(n)[:nmax] if n > nmax else np.arange(n)
    return {k: (v[sel] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in rd.items()}


def t2_furnace(root):
    out = {}
    for wl, view in (('S1', 'ZC'), ('LZ', 'V0')):
        ctx, _ = ctx_of(root, wl, view, res=128)
        rd = _reads(ctx)
        ns = ctx.n_cells(1) * C.NB
        one = {'one': {'R': F(np.ones(ns * 3, np.float32)), 'S': F(np.zeros(ns * 3, np.float32)), 'level': 1, 'm': 1}}
        r = ctx.probe_reads_in(rd, [('f', 1, 1, 'pt', 2, 'one')], 3, one, K=1)
        sel = rd['cls'] == 2
        a = r['f']['img'].sum((0, 1, 2)); b = rd['thr'][sel].sum(0) / rd['spp']
        out[wl] = {'probe': a.tolist(), 'thr': b.tolist(), 'max_rel': float(np.max(np.abs(a - b) / np.maximum(b, 1e-12))), 'reads': int(sel.sum())}
    return out, all(v['max_rel'] < 1e-4 and v['reads'] > 100 for v in out.values())


def t3_linearity(root):
    ctx1, _ = ctx_of(root, 'S1'); ctx2, _ = ctx_of(root, 'S1', scale=2.0)
    G1 = ctx1.incident_tables(1024, 99, encs={'c1': (1, 1)}); G2 = ctx2.incident_tables(1024, 99, encs={'c1': (1, 1)})
    sc = {k: float(np.max(np.abs(G2['c1'][k] - 2 * G1['c1'][k])) / max(float(np.abs(G1['c1'][k]).max()), 1e-12)) for k in ('R', 'S')}
    ctx, _ = ctx_of(root, 'S1', 'ZC', res=128)
    rd = _reads(ctx)
    Ga = ctx.incident_tables(1024, 7, encs={'c1': (1, 1)})['c1']; Gb = ctx.incident_tables(1024, 8, encs={'c1': (1, 1)})['c1']
    mk = lambda R, S: {'R': F(R.ravel().astype(np.float32)), 'S': F(S.ravel().astype(np.float32)), 'level': 1, 'm': 1}
    G = {'a': mk(Ga['R'], Ga['S']), 'b': mk(Gb['R'], Gb['S']), 'ab': mk(2 * Ga['R'] + 3 * Gb['R'], 2 * Ga['S'] + 3 * Gb['S']),
         'z': mk(0 * Ga['R'], 0 * Ga['S'])}
    res = {}
    for cls, mode in ((2, 'pt'), (1, 'pt1')):
        r = ctx.probe_reads_in(rd, [(k, 1, 1, mode, cls, k) for k in ('a', 'b', 'ab', 'z')], 5, G, K=1)
        # affine in the table: contributions before the first object visit (class 1) do not depend on it (z = that part)
        lhs = r['ab']['img']; rhs = 2 * r['a']['img'] + 3 * r['b']['img'] - 4 * r['z']['img']
        res[f'cls{cls}'] = float(np.abs(lhs - rhs).max() / max(np.abs(lhs).max(), 1e-12))
    out = {'scale_rel': sc, 'superposition_rel': res}
    return out, max(sc.values()) < 1e-5 and max(res.values()) < 1e-5


def t4_energy(root):
    ctx, cfg = ctx_of(root, 'S1')
    G = ctx.incident_tables(16384, 31, encs={'c1': (1, 1), 's16': (4, 16)})
    EG = (G['c1']['S'] * G['c1']['W'][..., None]).sum(1)[:, 0]
    old = C.PSRC; C.PSRC = 1024
    try:
        E = ctx.source(cfg['lights'], 16, 1)[ctx.L.NRECT:].sum(1)[:, 0]
    finally:
        C.PSRC = old
    wsum = {e: float(np.max(np.abs(G[e]['W'].sum(1) / np.pi - 1))) for e in G}
    out = {'total_ratio': float(EG.sum() / E.sum()), 'W_sum_over_pi_maxdev': wsum}
    return out, abs(out['total_ratio'] - 1) < 0.03 and max(wsum.values()) < 0.01


def t5_output(root):
    out = {}
    for wl, view in (('S1', 'ZC'), ('LZ', 'VTL')):
        ctx, _ = ctx_of(root, wl, view, res=128)
        rd = _reads(ctx)
        var = [('pt', 1, 1, 'pt', 2), ('SA', 1, 1, 'SA', 2), ('pt1', 1, 1, 'pt1', 1), ('S1', 1, 1, 'S1', 1)]
        a = ctx.probe_reads(rd, var, 13, K=2)
        b = ctx.probe_reads_in(rd, [v + (None,) for v in var], 13, {}, K=2)
        out[wl] = {v[0]: float(np.abs(a[v[0]]['img'] - b[v[0]]['img']).max() / max(np.abs(a[v[0]]['img']).max(), 1e-12)) for v in var}
    return out, all(x < 1e-5 for d in out.values() for x in d.values())


if __name__ == '__main__':
    root = Path(sys.argv[1]); (root / 'A').mkdir(parents=True, exist_ok=True)
    res = {}
    for name, f in (('T1_encoding', t1_encoding), ('T2_furnace', t2_furnace), ('T3_linearity', t3_linearity), ('T4_energy', t4_energy),
                    ('T5_output_contract', t5_output)):
        d, ok = f(root)
        res[name] = {'pass': bool(ok), 'detail': d}
        print(name, 'PASS' if ok else 'FAIL', json.dumps(d), flush=True)
    (root / 'A' / 'tests.json').write_text(json.dumps(res, indent=1))
    print('ALL', 'PASS' if all(v['pass'] for v in res.values()) else 'FAIL')
