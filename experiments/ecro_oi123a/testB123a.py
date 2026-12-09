"""WL123A Stage B focused tests (development workloads S0 ZC, L1 VTLL: training lights, development seeds; no held-out evidence).

  python testB123a.py ROOT OUT.json

TB1 reduction: with all-zero masks the selective arms equal the ECRO arms (c1 (R1, SA1m1), c2 SA1m1); with all-one masks they equal the
    uniform fine arms (c1 (R16, FINE), c2 FINE); same reads and seeds; max abs image difference <= 1e-5 of the image maximum.
TB2 address at the new tiers: the test123a TA2 / TA3 checks for FINE[family] (SA16m16 sphere, SA4m256 lens) and room L = 16 (float32
    boundary ties within 1e-4 of an edge reported, not counted); the sphere level-16 frames come from the common_b.Layout formula: the
    same formula reproduces the Layout frame tables at levels 1, 2, 4, 8 (max abs <= 1e-6).
TB3 cell measure: test123a TA4 at sphere level 16 and lens level 4 (2 x 2 sub-cell occupancy 1/4 within 4 SE).
TB4 selection input: (i) lossless delta transport: exit flux = incident flux - truncated flux (relative 1e-6); room flux <= exit flux;
    (ii) determinism: the same seed gives identical slot / room flux; (iii) scale invariance: radiance x 2 doubles every flux (relative
    1e-6) and leaves both masks unchanged; (iv) minimality: the mask holds >= Q of the squared weight and dropping its smallest member
    falls below Q.
TB5 scale of the selective arms with fixed masks: radiance doubled in place (same scene instance) doubles c1_sel and c2_sel (relative
    total difference <= 1e-5).
TB6 per-lane tier selection with a partial mask (code review before the freeze): random 50 % slot / room masks; the selective start
    points / directions (object: class-2 reads; room: class-1 reads) equal, lane by lane, the coarse or fine start chosen by the mask at
    the read's own ECRO slot (tracer123.Ctx.slot(P, surf, W, 1, 1), W outgoing) / patch (max abs <= 1e-5).
TB7 realised table: with the TB4 slot mask, every flagged sample's fine entry (tracer123.Ctx.slot at the fine level / m) lies in
    tracerB123a.realised_fine; samples: the class-2 camera reads and 2^22 uniform surface points with uniform directions in the true-normal
    hemisphere; missed fraction of flagged samples <= 1e-4 each (the direction-grid undercount is sliver-sized)."""
import json, sys, time
from pathlib import Path
import math
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402
import jobsB123a as JB  # noqa: E402
import tracerB123a as TBB  # noqa: E402
import test123a as TT  # noqa: E402

TB, C, mi, dr = TBB.TB, TBB.C, TBB.mi, TBB.dr
F, U, I32 = TBB.F, TBB.U, TBB.I32
DEV = [('S0', 'ZC'), ('L1', 'VTLL')]
SEED_CAM, SEED_PR, SEED_M = 1239100001, 1239100002, 1239100003
N_PH = 1 << 22


def ctx_reads(root, wl, view):
    cfg = J.wl_cfg(root, wl)
    ctx = TBB.Ctx(cfg, J.view_cam(cfg, view), JB.RES, root=J.lens_dir(root))
    o = ctx.camera_b(TT.SPP, SEED_CAM, record='c12', launch_blocks=[TB.B_TOTAL])
    return cfg, ctx, o['reads']


def ta2_spec(ctx, rd, rng, spec):
    sel = np.nonzero(rd['cls'] == 2)[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
    S = U(rd['surf'][sel].astype(np.uint32))
    mode, lev, m = spec
    ua = [rng.random(len(sel)).astype(np.float32) for _ in range(4)]
    ps, nn, wd = ctx._probe_start_obj(P, W, S, lev, m, mode, [F(x) for x in ua])
    c0, _ = TT.obj_cell(ctx, P, S, lev); c1, _ = TT.obj_cell(ctx, ps, S, lev)
    tie = np.minimum.reduce([ua[0], 1 - ua[0], ua[1], 1 - ua[1]]) < 1e-4
    cell_ok = (c0 == c1) | tie
    dir_ok = TT.subbin(ctx, U(c0.astype(np.uint32)), lev, W, m) == TT.subbin(ctx, U(c0.astype(np.uint32)), lev, wd, m)
    return {'n': int(len(sel)), 'boundary_ties': int(((c0 != c1) & tie).sum()), 'cell_mismatch': float(1 - cell_ok.mean()),
            'dir_mismatch': float(1 - dir_ok.mean()), 'ok': bool(1 - cell_ok.mean() <= 1e-4 and 1 - dir_ok.mean() <= 1e-4)}


def ta3_L(ctx, rd, rng, L):
    sel = np.nonzero((rd['cls'] == 1) & (rd['pid'] >= 0))[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); PID = I32(rd['pid'][sel].astype(np.int32))
    g = lambda k: np.asarray(dr.gather(F, ctx.PTB, U(rd['pid'][sel].astype(np.uint32)) * TB.PTS + k))
    o = np.stack([g(0), g(1), g(2)], 1); e1 = np.stack([g(3), g(4), g(5)], 1); e2 = np.stack([g(6), g(7), g(8)], 1)
    ab = lambda q: (((q - o) * e1).sum(1) / (e1 * e1).sum(1), ((q - o) * e2).sum(1) / (e2 * e2).sum(1))
    a0, b0 = ab(rd['p'][sel].astype(np.float64))
    ua = [rng.random(len(sel)).astype(np.float32) for _ in range(2)]
    ps, nn = ctx._probe_start_rect(P, PID, L, 'S1', [F(x) for x in ua])
    q = np.stack([np.asarray(ps.x), np.asarray(ps.y), np.asarray(ps.z)], 1).astype(np.float64)
    a1, b1 = ab(q)
    f = lambda a: np.clip(np.floor(a * L), 0, L - 1)
    near = lambda a: np.abs(a * L - np.round(a * L)) < 1e-4 * 1
    mis = (f(a0) != f(a1)) | (f(b0) != f(b1))
    tie = near(a0) | near(b0) | (np.minimum.reduce([ua[0], 1 - ua[0], ua[1], 1 - ua[1]]) < 1e-4)
    r = float(np.mean(mis & ~tie))
    return {'n': int(len(sel)), 'boundary_ties': int((mis & tie).sum()), 'mismatch': r, 'ok': r <= 1e-4}


def _np3(v):
    return np.stack([np.asarray(v.x), np.asarray(v.y), np.asarray(v.z)], 1).astype(np.float64)


def tb6(ctx, rd, rng, FN):
    out = {}
    sel = np.nonzero(rd['cls'] == 2)[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
    S = U(rd['surf'][sel].astype(np.uint32))
    u = [F(rng.random(len(sel)).astype(np.float32)) for _ in range(4)]
    mk = (rng.random(ctx.n_slots1()) < 0.5).astype(np.uint32)
    ctx.set_osel(mk, JB.ECRO, FN)
    try:
        got = ctx._probe_start_obj(P, W, S, 1, 1, 'SA', u)
    finally:
        ctx.OSEL = None
    co = ctx._probe_start_obj(P, W, S, 1, 1, 'SA', u); fi = ctx._probe_start_obj(P, W, S, FN[1], FN[2], FN[0], u)
    fl = mk[np.asarray(ctx.slot(P, S, W, 1, 1), np.int64)] > 0
    d = max(float(np.abs(_np3(g) - np.where(fl[:, None], _np3(f), _np3(c))).max()) for g, c, f in zip(got, co, fi))
    sep = float(np.abs(_np3(co[2]) - _np3(fi[2])).max())
    out['obj'] = {'n': int(len(sel)), 'flagged_frac': float(fl.mean()), 'max_abs': d, 'coarse_fine_max_sep': sep, 'ok': d <= 1e-5 and 0.2 < fl.mean() < 0.8}
    sel = np.nonzero((rd['cls'] == 1) & (rd['pid'] >= 0))[0][:200000]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); PID = I32(rd['pid'][sel].astype(np.int32))
    u = [F(rng.random(len(sel)).astype(np.float32)) for _ in range(2)]
    mr = (rng.random(ctx.L.NRECT) < 0.5).astype(np.uint32)
    ctx.set_rsel(mr, 1, JB.R_FINE)
    try:
        got = ctx._probe_start_rect(P, PID, 1, 'S1', u)
    finally:
        ctx.RSEL = None
    co = ctx._probe_start_rect(P, PID, 1, 'S1', u); fi = ctx._probe_start_rect(P, PID, JB.R_FINE, 'S1', u)
    fl = mr[rd['pid'][sel].astype(np.int64)] > 0
    d = max(float(np.abs(_np3(g) - np.where(fl[:, None], _np3(f), _np3(c))).max()) for g, c, f in zip(got, co, fi))
    out['room'] = {'n': int(len(sel)), 'flagged_frac': float(fl.mean()), 'max_abs': d, 'ok': d <= 1e-5 and 0.2 < fl.mean() < 0.8}
    return out


def tb7(ctx, rd, rng, FN, ms):
    real = ctx.realised_fine(ms, FN)
    _, lf, m = FN

    def miss(P, S, W):
        s1 = np.asarray(ctx.slot(P, S, W, 1, 1), np.int64); sf = np.asarray(ctx.slot(P, S, W, lf, m), np.int64)
        fl = ms[s1] > 0
        return int(fl.sum()), int((fl & ~real[sf]).sum())
    out = {}
    sel = np.nonzero(rd['cls'] == 2)[0]
    P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
    nf, nm = miss(P, U(rd['surf'][sel].astype(np.uint32)), W)
    out['camera_reads'] = {'n': int(len(sel)), 'flagged': nf, 'missed': nm, 'ok': nf > 0 and nm <= 1e-4 * nf}
    n = 1 << 22
    if ctx.obj_sphere:
        z = 1 - 2 * rng.random(n); ph = 2 * math.pi * rng.random(n); rr = np.sqrt(1 - z * z)
        nn = np.stack([rr * np.cos(ph), z, rr * np.sin(ph)], 1); pp = np.asarray(ctx.L.SC, np.float64)[None] + C.R_SPH * nn
        surf = np.zeros(n, np.uint32)
    else:
        LB = TBB.LB; c = np.asarray(ctx.L.LC, np.float64)
        fa = np.array([LB.CAP_AREA, LB.CAP_AREA, LB.RIM_AREA]); surf = rng.choice(3, n, p=fa / fa.sum()).astype(np.uint32)
        a = rng.random(n); ph = 2 * math.pi * rng.random(n) - math.pi
        pp = np.zeros((n, 3)); nn = np.zeros((n, 3))
        for sf in (0, 1):
            k = surf == sf; pp[k], nn[k] = LB.cap_point(c, sf == 0, a[k], ph[k])
        k = surf == 2; pp[k], nn[k] = LB.rim_point(c, a[k], ph[k])
    # uniform direction in the true-normal hemisphere
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d *= np.sign((d * nn).sum(1))[:, None]
    P = mi.Point3f(*[F(np.ascontiguousarray(pp[:, k].astype(np.float32))) for k in range(3)])
    W = mi.Vector3f(*[F(np.ascontiguousarray(d[:, k].astype(np.float32))) for k in range(3)])
    nf, nm = miss(P, U(surf), W)
    out['surface_samples'] = {'n': n, 'flagged': nf, 'missed': nm, 'ok': nf > 0 and nm <= 1e-4 * nf}
    out['n_realised'] = int(real.sum()); out['n_nominal'] = int(ms.sum()) * lf * lf * m
    return out


def main(root, outfn):
    root = Path(root); res = {}; rng = np.random.default_rng(12392)
    t0 = time.perf_counter()
    for wl, view in DEV:
        r = {}
        cfg, ctx, rd = ctx_reads(root, wl, view)
        fam = wl[0]; FN = JB.FINE[fam]
        ns, nr = ctx.n_slots1(), ctx.L.NRECT
        # ---------------------------------------------------------------- TB1
        z_s, z_r = np.zeros(ns, np.uint32), np.zeros(nr, np.uint32); o_s, o_r = np.ones(ns, np.uint32), np.ones(nr, np.uint32)
        S1, E = ('S1', 1, 1), JB.ECRO
        pairs = [(('c1_selz', 1, S1, E, (z_s, E, FN), (z_r, 1, JB.R_FINE)), ('c1_base', 1, S1, E, None, None)),
                 (('c1_selo', 1, S1, E, (o_s, E, FN), (o_r, 1, JB.R_FINE)), ('c1_uni', 1, ('S1', JB.R_FINE, 1), FN, None, None)),
                 (('c2_selz', 2, E, None, (z_s, E, FN), None), ('c2_base', 2, E, None, None, None)),
                 (('c2_selo', 2, E, None, (o_s, E, FN), None), ('c2_uni', 2, FN, None, None, None))]
        r['TB1'] = {}
        for a, b in pairs:
            oa = ctx.probe_reads_sel(rd, [a], SEED_PR, K=1); ob = ctx.probe_reads_sel(rd, [b], SEED_PR, K=1)
            d = float(np.abs(oa[a[0]]['img'] - ob[b[0]]['img']).max()); mx = float(np.abs(ob[b[0]]['img']).max())
            r['TB1'][f'{a[0]}=={b[0]}'] = {'max_abs': d, 'img_max': mx, 'total': float(ob[b[0]]['img'].sum()), 'ok': d <= 1e-5 * max(mx, 1e-30)}
        # ---------------------------------------------------------------- TB2 / TB3
        r['TB2'] = {'obj_' + '%s%dm%d' % FN: ta2_spec(ctx, rd, rng, FN), 'room_L16': ta3_L(ctx, rd, rng, JB.R_FINE)}
        if ctx.obj_sphere:
            mx = max(float(np.abs(np.asarray(TB.Ctx._frame_table(ctx, l)).reshape(-1, 9) - TBB.sphere_frames(l)).max()) for l in (1, 2, 4, 8))
            r['TB2']['sphere_frames'] = {'max_abs': mx, 'ok': mx <= 1e-6}
        sel = np.nonzero(rd['cls'] == 2)[0][:100000]
        P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
        S = U(rd['surf'][sel].astype(np.uint32))
        lev = FN[1]
        ps, nn, wd = ctx._probe_start_obj(P, W, S, lev, 1, 'S', [F(rng.random(len(sel)).astype(np.float32)) for _ in range(4)])
        _, sc = TT.obj_cell(ctx, ps, S, lev, sub=2)
        frac = np.bincount(sc, minlength=4)[:4] / len(sc); se = math.sqrt(0.25 * 0.75 / len(sc))
        r['TB3'] = {f'l{lev}': {'n': int(len(sc)), 'frac': frac.tolist(), 'ok': bool(np.abs(frac - 0.25).max() <= 4 * se)}}
        # ---------------------------------------------------------------- TB4
        a1 = ctx.caustic_flux(N_PH, SEED_M); a2 = ctx.caustic_flux(N_PH, SEED_M)
        cons = abs(a1['exit'] - (a1['incident'] - a1['truncated'])) / max(a1['incident'], 1e-30)
        det = bool(np.array_equal(a1['slot'], a2['slot']) and np.array_equal(a1['room'], a2['room']))
        cfg0 = ctx.cfg; c2 = json.loads(json.dumps(cfg0))
        for lt in c2['lights']:
            lt['L'] = [2 * x for x in lt['L']]
        ctx.cfg = c2
        a3 = ctx.caustic_flux(N_PH, SEED_M)
        ctx.cfg = cfg0
        rel = max(float(np.abs(a3['slot'] - 2 * a1['slot']).max() / max(np.abs(a1['slot']).max(), 1e-30)),
                  float(np.abs(a3['room'] - 2 * a1['room']).max() / max(np.abs(a1['room']).max(), 1e-30)))
        wS = lambda a: JB.slot_weight(ctx, a['slot']); wR = lambda a: JB.room_weight(ctx, a['room'])
        m1s, m3s = TBB.coverage_mask(wS(a1), JB.Q), TBB.coverage_mask(wS(a3), JB.Q)
        m1r, m3r = TBB.coverage_mask(wR(a1), JB.Q), TBB.coverage_mask(wR(a3), JB.Q)

        def minimal(w, mk):
            if mk.sum() == 0:
                return w.sum() == 0
            tot = w.sum(); held = w[mk > 0].sum(); smallest = w[mk > 0].min()
            return bool(held >= JB.Q * tot * (1 - 1e-12) and held - smallest < JB.Q * tot)
        r['TB4'] = {'conservation': {'rel': cons, 'room_le_exit': bool(a1['room'].sum() <= a1['exit'] * (1 + 1e-9)),
                                     'incident': a1['incident'], 'exit': a1['exit'], 'truncated': a1['truncated'],
                                     'ok': bool(cons <= 1e-6 and a1['room'].sum() <= a1['exit'] * (1 + 1e-9) and a1['incident'] > 0)},
                    'determinism': {'ok': det},
                    'scale': {'rel': rel, 'masks_equal': bool(np.array_equal(m1s, m3s) and np.array_equal(m1r, m3r)),
                              'ok': bool(rel <= 1e-6 and np.array_equal(m1s, m3s) and np.array_equal(m1r, m3r))},
                    'minimal': {'n_slot': int(m1s.sum()), 'n_room': int(m1r.sum()), 'ok': bool(minimal(wS(a1), m1s) and minimal(wR(a1), m1r))}}
        # ---------------------------------------------------------------- TB5
        av = [v for v in JB.variants(fam, m1s, m1r, True) if v[0] in ('c1_sel', 'c2_sel')]
        o1 = ctx.probe_reads_sel(rd, av, SEED_PR, K=1)
        prm = mi.traverse(ctx.scene); keys = [kk for kk in prm.keys() if kk.endswith('emitter.radiance.value')]
        orig = {kk: type(prm[kk])(prm[kk]) for kk in keys}
        for kk in keys:
            prm[kk] = prm[kk] * 2.0
        prm.update()
        o2 = ctx.probe_reads_sel(rd, av, SEED_PR, K=1)
        for kk in keys:
            prm[kk] = orig[kk]
        prm.update()
        r['TB5'] = {}
        for v in av:
            a, b = o1[v[0]]['img'].sum(), o2[v[0]]['img'].sum()
            rr = float(abs(b - 2 * a) / max(abs(2 * a), 1e-30))
            r['TB5'][v[0]] = {'rel': rr, 'ok': rr <= 1e-5}
        # ---------------------------------------------------------------- TB6
        r['TB6'] = tb6(ctx, rd, rng, FN)
        # ---------------------------------------------------------------- TB7
        r['TB7'] = tb7(ctx, rd, rng, FN, m1s)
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
    Path(outfn).write_text(json.dumps(res, indent=1, default=float))
    print('all_pass', res['all_pass'], 'checks', len(oks), 'failed', len(oks) - sum(oks))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
