"""WL123A Stage A focused tests (development workloads only: training lights, development seeds; no held-out evidence).

  python test123a.py ROOT OUT.json        (ROOT with wl119a/ and lens_cache/; development workloads S0 ZC, L1 VTLL)

TA1 reduction to the base: probe_reads_a reproduces the unchanged WL123 tracer on the same reads and seed: class 1
    ('S1', 1) + sender ('SA', 1, 1) = WL123 c1_es_X; ('S1', 1) + exact = c1_ec_X; ('pt1', 1) + exact = c1_pt_X; class 2 ('SA', 1, 1) =
    c2_ec_X, ('pt', 1, 1) = c2_pt_X; max abs image difference <= 1e-5 of the image maximum (the WL123 T5 form: the only differences are
    the order of atomic float accumulation, which is nondeterministic on CUDA).
TA2 sender address: for object reads (p, w, surf) and every tested sender spec, the re-drawn start point lies in the object cell of p at
    the spec's level (mode S / SA; mode pt / A: the point is p), and the re-drawn direction lies in the sub-bin of w (m = k x k of the
    ECRO bin in that cell's patch-centre frame; mode A / SA; mode S: the direction is w); fraction of mismatches <= 1e-4, where a cell
    mismatch whose sampling fraction (u0, u1) lies within 1e-4 of a cell edge is a float32 boundary tie and not counted (reported).
    (Development change before the freeze: the first form counted ties and failed on the development lens at S8 with 1 of 6,036
    samples; a 241,440-sample diagnostic found 15 mismatches over five specs, all on the bottom cap, all with u within 3.4e-5 of an
    edge.)
TA3 room address: for stationary-rectangle reads and L in 1, 2, 4, 8, the 'S1' start lies in the read's L x L sub-cell of its patch
    (mismatch fraction <= 1e-4) and on the patch plane (|offset| <= 1e-5 m).
TA4 cell measure: within an object cell, mode-S points are uniform in area: the occupancy of the 2 x 2 sub-cells (equal area in the
    tracer_b cell parametrisation) is 1/4 each within 4 binomial SE (sphere and lens, levels 1, 2, 4).
TA5 scale: with every light radiance doubled (same reads, seeds), every Stage A arm doubles (relative total difference <= 1e-5).
    (Amendment 1, after the frozen form failed in the chain's test step on the development lens and before any Stage A evidence: the
    frozen form doubled the radiance in a rebuilt scene; rebuilding the identical lens scene alone changes a few path lanes (identical
    configuration rebuilt: 4.2e-5 relative, 8 pixels; same instance re-run: 2e-11), so the radiance is now doubled in place in the same
    scene instance (mitsuba traverse / update) and restored afterwards; the 1e-5 criterion is unchanged.)
TA6 superposition (in expectation): with both light spheres present in every configuration (the lights are physical black spheres, so
    removing one would change the geometry), the arms with both lights on equal the sum of the arms with one light at zero radiance
    within 4 SE (8 x 8 block resampling of the total; independent streams per configuration).
TA7 sender re-draw machinery: the class-1 arm with the exact sender spec ('pt', 1, 1) re-drawn at entry (WL123 _walk_sb, out 'snd') agrees
    with the exact walk (out None) within 4 SE in total and its exhausted-entry fraction is <= 1e-3."""
import json, sys, time
from pathlib import Path
import math
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402
import jobs123a as JA  # noqa: E402
import tracer123a as TA  # noqa: E402

TB, C, mi, dr = TA.TB, TA.C, TA.mi, TA.dr
F, U, I32 = TA.F, TA.U, TA.I32
DEV = [('S0', 'ZC'), ('L1', 'VTLL')]
SPP = 4
SEED_CAM, SEED_PR = 1239000001, 1239000002
SNDS = ['SA1m1', 'SA2m4', 'SA4m16', 'SA8m64', 'S1', 'S8', 'A1', 'A64']


def ctx_reads(root, wl, view, cfg=None, spp=SPP):
    cfg = cfg or J.wl_cfg(root, wl)
    ctx = TA.Ctx(cfg, J.view_cam(cfg, view), JA.RES, root=J.lens_dir(root))
    bk = [TB.B_TOTAL]
    o = ctx.camera_b(spp, SEED_CAM, record='c12', launch_blocks=bk)
    return ctx, o['reads']


def subbin(ctx, cell, level, w, m):
    t, bv, n = ctx._cell_frame(cell, level)
    x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
    k = int(round(math.sqrt(m)))
    zb = dr.clamp(dr.floor(z * C.NZ * k), 0, C.NZ * k - 1)
    pb = dr.clamp(dr.floor((dr.atan2(y, x) + math.pi) * (C.NPHI * k / (2 * math.pi))), 0, C.NPHI * k - 1)
    return np.asarray(zb, np.int64) * 100000 + np.asarray(pb, np.int64)


def obj_cell(ctx, p, s, level, sub=1):
    c, sc = ctx.sphere_cell(p, level, sub) if ctx.obj_sphere else ctx.lens_cell(p, s, level, sub)
    return np.asarray(c, np.int64), np.asarray(sc, np.int64)


def ta2(ctx, rd, rng):
    sel = np.nonzero(rd['cls'] == 2)[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
    S = U(rd['surf'][sel].astype(np.uint32))
    out = {}
    for tok in SNDS:
        mode, lev, m = JA.snd_spec(tok)
        ua = [rng.random(len(sel)).astype(np.float32) for _ in range(4)]
        uu = [F(x) for x in ua]
        ps, nn, wd = ctx._probe_start_obj(P, W, S, lev, m, mode, uu)
        c0, _ = obj_cell(ctx, P, S, lev); c1, _ = obj_cell(ctx, ps, S, lev)
        pt_same = np.asarray(dr.norm(ps - P)) <= 1e-6
        tie = np.minimum.reduce([ua[0], 1 - ua[0], ua[1], 1 - ua[1]]) < 1e-4
        n_tie = int(((c0 != c1) & tie).sum()) if mode in ('S', 'SA') else 0
        cell_ok = ((c0 == c1) | tie) if mode in ('S', 'SA') else pt_same
        cell = U(c0.astype(np.uint32))
        if mode in ('A', 'SA'):
            dir_ok = subbin(ctx, cell, lev, W, m) == subbin(ctx, cell, lev, wd, m)
        else:
            dir_ok = np.asarray(dr.norm(wd - W)) <= 1e-6
        # S-mode spread check: the re-drawn points really move (not a silent exact read)
        moved = float(np.mean(np.asarray(dr.norm(ps - P)) > 1e-6)) if mode in ('S', 'SA') else None
        out[tok] = {'n': int(len(sel)), 'boundary_ties': n_tie, 'cell_mismatch': float(1 - cell_ok.mean()), 'dir_mismatch': float(1 - dir_ok.mean()), 'moved': moved,
                    'ok': bool(1 - cell_ok.mean() <= 1e-4 and 1 - dir_ok.mean() <= 1e-4 and (moved is None or moved > 0.99))}
    return out


def ta3(ctx, rd, rng):
    sel = np.nonzero((rd['cls'] == 1) & (rd['pid'] >= 0))[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); PID = I32(rd['pid'][sel].astype(np.int32))
    g = lambda k: np.asarray(dr.gather(F, ctx.PTB, U(rd['pid'][sel].astype(np.uint32)) * TB.PTS + k))
    o = np.stack([g(0), g(1), g(2)], 1); e1 = np.stack([g(3), g(4), g(5)], 1); e2 = np.stack([g(6), g(7), g(8)], 1); n = np.stack([g(15), g(16), g(17)], 1)
    ab = lambda q: (((q - o) * e1).sum(1) / (e1 * e1).sum(1), ((q - o) * e2).sum(1) / (e2 * e2).sum(1))
    a0, b0 = ab(rd['p'][sel].astype(np.float64))
    out = {}
    for L in (1, 2, 4, 8):
        uu = [F(rng.random(len(sel)).astype(np.float32)) for _ in range(2)]
        ps, nn = ctx._probe_start_rect(P, PID, L, 'S1', uu)
        q = np.stack([np.asarray(ps.x), np.asarray(ps.y), np.asarray(ps.z)], 1).astype(np.float64)
        a1, b1 = ab(q)
        f = lambda a: np.clip(np.floor(a * L), 0, L - 1)
        mis = float(np.mean((f(a0) != f(a1)) | (f(b0) != f(b1))))
        off = float(np.abs(((q - o) * n).sum(1)).max())
        out[f'L{L}'] = {'n': int(len(sel)), 'mismatch': mis, 'plane_offset_max': off, 'ok': bool(mis <= 1e-4 and off <= 1e-5)}
    return out


def ta4(ctx, rd, rng):
    sel = np.nonzero(rd['cls'] == 2)[0][:100000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
    S = U(rd['surf'][sel].astype(np.uint32))
    out = {}
    for lev in (1, 2, 4):
        uu = [F(rng.random(len(sel)).astype(np.float32)) for _ in range(4)]
        ps, nn, wd = ctx._probe_start_obj(P, W, S, lev, 1, 'S', uu)
        _, sc = obj_cell(ctx, ps, S, lev, sub=2)
        frac = np.bincount(sc, minlength=4)[:4] / len(sc)
        se = math.sqrt(0.25 * 0.75 / len(sc))
        out[f'l{lev}'] = {'n': int(len(sc)), 'frac': frac.tolist(), 'max_z': float(np.abs(frac - 0.25).max() / se),
                          'ok': bool(np.abs(frac - 0.25).max() <= 4 * se)}
    return out


def arms(wl, view):
    v = JA.variants(wl, view)
    keep = {'c2_pt', 'c2_SA1m1', 'c2_SA4m16', 'c1_pt_x', 'c1_R1_x', 'c1_R1_SA1m1', 'c1_pt_SA4m16', 'c1_R8_SA8m64'}
    return [x for x in v if x[0] in keep]


def totals(o, names):
    return {n: o[n]['img'].sum(0) for n in names}


def blocks(o, n, res=JA.RES):
    im = o[n]['img'].reshape(res, res, 2, 3).sum((2, 3))
    return im.reshape(res // 8, 8, res // 8, 8).sum((1, 3)).ravel()


def main(root, outfn):
    root = Path(root); res = {}; rng = np.random.default_rng(1239)
    t0 = time.perf_counter()
    for wl, view in DEV:
        r = {}
        cfg = J.wl_cfg(root, wl)
        ctx, rd = ctx_reads(root, wl, view, cfg)
        # ---------------------------------------------------------------- TA1
        base = [('c1_es_X', 1, 1, 'S1', 1, None, 'snd'), ('c1_ec_X', 1, 1, 'S1', 1, None, None), ('c1_pt_X', 1, 1, 'pt1', 1, None, None),
                ('c2_ec_X', 1, 1, 'SA', 2, None, None), ('c2_pt_X', 1, 1, 'pt', 2, None, None)]
        new = [('c1_R1_SA1m1', 1, ('S1', 1, 1), ('SA', 1, 1)), ('c1_R1_x', 1, ('S1', 1, 1), None), ('c1_pt_x', 1, ('pt1', 1, 1), None),
               ('c2_SA1m1', 2, ('SA', 1, 1), None), ('c2_pt', 2, ('pt', 1, 1), None)]
        import tracer123b as TBB
        ob = {}
        for v in base:
            c = TBB.Ctx.__new__(TBB.Ctx); c.__dict__ = ctx.__dict__
            ob.update(TBB.Ctx.probe_reads_b(c, rd, [v], SEED_PR, {}, K=1))
        on = ctx.probe_reads_a(rd, new, SEED_PR, K=1)
        r['TA1'] = {}
        for vb, vn in zip(base, new):
            d = float(np.abs(ob[vb[0]]['img'] - on[vn[0]]['img']).max())
            mx = float(np.abs(ob[vb[0]]['img']).max())
            r['TA1'][f'{vb[0]}=={vn[0]}'] = {'max_abs': d, 'img_max': mx, 'total': float(on[vn[0]]['img'].sum()), 'ok': d <= 1e-5 * mx}
        # ---------------------------------------------------------------- TA2-TA4
        r['TA2'] = ta2(ctx, rd, rng); r['TA3'] = ta3(ctx, rd, rng); r['TA4'] = ta4(ctx, rd, rng)
        # ---------------------------------------------------------------- TA5 scale
        av = arms(wl, view)
        o1 = ctx.probe_reads_a(rd, av, SEED_PR, K=1)
        prm = mi.traverse(ctx.scene); keys = [kk for kk in prm.keys() if kk.endswith('emitter.radiance.value')]
        assert len(keys) == len(cfg['lights']), keys
        orig = {kk: type(prm[kk])(prm[kk]) for kk in keys}
        for kk in keys:
            prm[kk] = prm[kk] * 2.0
        prm.update()
        o2 = ctx.probe_reads_a(rd, av, SEED_PR, K=1)
        for kk in keys:
            prm[kk] = orig[kk]
        prm.update()
        r['TA5'] = {}
        for v in av:
            a, b = o1[v[0]]['img'].sum(), o2[v[0]]['img'].sum()
            rel = float(abs(b - 2 * a) / max(abs(2 * a), 1e-30))
            r['TA5'][v[0]] = {'rel': rel, 'ok': rel <= 1e-5}
        # ---------------------------------------------------------------- TA6 superposition (second light: the next C2 light of the same group)
        li = int(wl[1:]); lj = li + 1
        cfgB = J.wl_cfg(root, f'{wl[0]}{lj}')
        assert cfgB['object'] == cfg['object']
        zero = lambda lt: dict(lt, L=[0.0, 0.0, 0.0])
        cfgAB = json.loads(json.dumps(cfg)); cfgAB['lights'] = cfg['lights'] + cfgB['lights']
        cfgA0 = json.loads(json.dumps(cfgAB)); cfgA0['lights'] = [cfgAB['lights'][0], zero(cfgAB['lights'][1])]
        cfgB0 = json.loads(json.dumps(cfgAB)); cfgB0['lights'] = [zero(cfgAB['lights'][0]), cfgAB['lights'][1]]
        mk = lambda c: TA.Ctx(c, J.view_cam(cfg, view), JA.RES, root=J.lens_dir(root))
        oA = mk(cfgA0).probe_reads_a(rd, av, SEED_PR + 7, K=1)
        oB = mk(cfgB0).probe_reads_a(rd, av, SEED_PR + 11, K=1)
        oAB = mk(cfgAB).probe_reads_a(rd, av, SEED_PR + 23, K=1)
        r['TA6'] = {}
        for v in av:
            ba, bb, bab = blocks(oA, v[0]), blocks(oB, v[0]), blocks(oAB, v[0])
            d = bab - ba - bb
            nb = len(d); se = float(np.std(d, ddof=1) * math.sqrt(nb))
            tot = float(d.sum()); ref = float(bab.sum())
            r['TA6'][v[0]] = {'diff_total': tot, 'ab_total': ref, 'se': se, 'z': tot / max(se, 1e-30), 'ok': bool(abs(tot) <= 4 * se)}
        # ---------------------------------------------------------------- TA7 exact-spec re-draw vs exact walk
        v7 = [('c1_pt_ptsnd', 1, ('pt1', 1, 1), ('pt', 1, 1)), ('c1_pt_x', 1, ('pt1', 1, 1), None)]
        o7 = ctx.probe_reads_a(rd, v7, SEED_PR + 37, K=1)
        ba, bb = blocks(o7, 'c1_pt_ptsnd'), blocks(o7, 'c1_pt_x')
        d = ba - bb; se = float(np.std(d, ddof=1) * math.sqrt(len(d)))
        e = o7['c1_pt_ptsnd']
        ex = e['entry_exhausted'] / max(e['entries'], 1)
        r['TA7'] = {'diff_total': float(d.sum()), 'total': float(bb.sum()), 'se': se, 'entries': int(e['entries']), 'exhausted_frac': ex,
                    'ok': bool(abs(d.sum()) <= 4 * se and ex <= 1e-3)}
        res[f'{wl}_{view}'] = r
        del ctx
    oks = []

    def walk(x):
        if isinstance(x, dict):
            if 'ok' in x:
                oks.append(bool(x['ok']))
            for v in x.values():
                walk(v)
    walk(res)
    res['all_pass'] = bool(oks) and all(oks); res['n_checks'] = len(oks); res['s'] = time.perf_counter() - t0
    Path(outfn).write_text(json.dumps(res, indent=1))
    print('all_pass', res['all_pass'], 'checks', len(oks), 'failed', len(oks) - sum(oks))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
