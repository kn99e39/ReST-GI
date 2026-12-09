"""WL123A Stage C focused tests (development workloads S0 ZC, L1 VTLL: training lights, development seeds; no held-out evidence).

  python testC123a.py ROOT OUT.json

TC1 re-implementation and reduction: (i) tracerC123a.probe_reads_b / _walk_sb without a functional term reproduce the tracer123b
    originals (bound on the same scene instance) for c2 (SA1m1) and c1 (S1, sender SA1m1) (max abs image difference <= 1e-5 of the image
    maximum); (ii) a functional variant with empty dims equals the ECRO arm (same bound); (iii) paired paths: c2_F / c1_F have the same
    read count, read exhaustion, entry count and entry exhaustion as c2_base / c1_base (the weight changes no path).
TC2 sub-slot coordinates: for table-probe draws at level 1, m 1 (object: class-2 reads; room: class-1 reads) the coordinates of the drawn
    point / direction (tracerC123a.obj_sub_coords / rect_sub_coords) equal the draw's uniforms (|diff| <= 1e-3 except within 1e-3 of a
    slot edge; mismatched fraction <= 1e-4).
TC3 weight identity: (i) the Dr.Jit weight equals weight_np (max abs 1e-5); (ii) by 2-point Gauss-Legendre quadrature per dimension
    (exact here) E_u[w(u, r) (a + b.u)] = a + b.r
    for random a, b, r (max abs 1e-9) and the term averages to zero over r (max abs 1e-12).
TC4 scale: radiance doubled in place (same scene instance) doubles c1_F and c2_F (relative total difference <= 1e-5).
TC5 non-negativity input: slot_field and rect_field are deterministic for a seed; valid fraction of the slot draws > 0.5.
TC6 valid-set moments: (i) fully valid slots carry the exact box moments and their weight equals the box weight (max abs 1e-5);
    (ii) on independent table-probe draws under the validity rule (256 per slot, every slot with a term), the pooled mean of w - 1 at a
    fixed valid read configuration per slot is within max(4 SE, 0.005) of 0 (descriptive: the same for the box weight 1 + 12 sum (u - 1/2)
    (r - 1/2) on partially valid slots).
TC7 estimator (numpy, synthetic partially valid slots): lin_fit with the valid draws' own moments reproduces an exactly linear field at
    the draws (max abs 1e-9); with values independent of u (mean 0.05, sd 0.5: fitted L_F crosses zero) the floor is positive and the
    negative fraction is within 0.02 (about 4 SD of this size) of the permuted floor; dedicated seed."""
import json, sys, time, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402
import jobsB123a as JB  # noqa: E402
import jobsC123a as JC  # noqa: E402
import tracerC123a as TC  # noqa: E402
import tracer123b as T123B  # noqa: E402
import tracer123a as T123A  # noqa: E402

TB, C, mi, dr = TC.TB, TC.C, TC.mi, TC.dr
F, U, I32 = TC.F, TC.U, TC.I32
DEV = [('S0', 'ZC'), ('L1', 'VTLL')]
SEED_CAM, SEED_PR = 1239200001, 1239200002
SPP = 4


def imgcmp(a, b):
    d = float(np.abs(a - b).max()); mx = float(np.abs(b).max())
    return {'max_abs': d, 'img_max': mx, 'ok': d <= 1e-5 * max(mx, 1e-30)}


def main(root, outfn):
    root = Path(root); res = {}; rng = np.random.default_rng(12393)
    t0 = time.perf_counter()
    for wl, view in DEV:
        r = {}
        cfg = J.wl_cfg(root, wl)
        ctx = TC.Ctx(cfg, J.view_cam(cfg, view), JC.RES, root=J.lens_dir(root))
        rd = ctx.camera_b(SPP, SEED_CAM, record='c12', launch_blocks=[TB.B_TOTAL])['reads']
        E, S1 = JC.ECRO, ('S1', 1, 1)
        # ---------------------------------------------------------------- TC1
        r['TC1'] = {}
        mine = ctx.probe_reads_c(rd, [('c2_base', 2, E, None, None, None, None), ('c1_base', 1, S1, E, None, None, None),
                                      ('c2_Fz', 2, E, None, {'read': ()}, None, None),
                                      ('c1_Fz', 1, S1, E, {'read': (), 'snd': ()}, None, None)], SEED_PR, K=1)
        ctx.probe_reads_b = types.MethodType(T123B.Ctx.probe_reads_b, ctx)
        ctx._walk_sb = types.MethodType(T123B.Ctx._walk_sb, ctx)
        ctx._redraw_entry = types.MethodType(T123A.Ctx._redraw_entry, ctx)
        try:
            orig = ctx.probe_reads_a(rd, [('c2_base', 2, E, None), ('c1_base', 1, S1, E)], SEED_PR, K=1)
        finally:
            del ctx.probe_reads_b, ctx._walk_sb, ctx._redraw_entry
        for n in ('c2_base', 'c1_base'):
            r['TC1'][f'{n}==original'] = imgcmp(mine[n]['img'], orig[n]['img'])
        r['TC1']['c2_Fz==c2_base'] = imgcmp(mine['c2_Fz']['img'], mine['c2_base']['img'])
        r['TC1']['c1_Fz==c1_base'] = imgcmp(mine['c1_Fz']['img'], mine['c1_base']['img'])
        av0 = [v for v in JC.variants(wl[0], np.zeros(ctx.n_slots1(), np.uint32), np.zeros(ctx.L.NRECT, np.uint32), True)
               if v[0] in ('c1_F', 'c2_F')]
        pf = ctx.probe_reads_c(rd, av0, SEED_PR, K=1)
        for a, b in (('c2_F', 'c2_base'), ('c1_F', 'c1_base')):
            ks = ('n', 'exhausted', 'entries', 'entry_exhausted')
            r['TC1'][f'{a}_paired_paths'] = {k: [pf[a][k], mine[b][k]] for k in ks}
            r['TC1'][f'{a}_paired_paths']['ok'] = all(pf[a][k] == mine[b][k] for k in ks)
        # ---------------------------------------------------------------- TC2
        sel = np.nonzero(rd['cls'] == 2)[0][:200000]
        P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); W = mi.Vector3f(*[F(np.ascontiguousarray(rd['w'][sel, k])) for k in range(3)])
        S = U(rd['surf'][sel].astype(np.uint32))
        ua = [rng.random(len(sel)).astype(np.float32) for _ in range(4)]
        ps, nn, wd = ctx._probe_start_obj(P, W, S, 1, 1, 'SA', [F(x) for x in ua])
        cc = np.stack([np.asarray(x, np.float64) for x in ctx.obj_sub_coords(ps, S, wd)], 1); uu = np.stack(ua, 1).astype(np.float64)
        edge = np.minimum(uu, 1 - uu).min(1) < 1e-3
        mis = (np.abs(cc - uu).max(1) > 1e-3) & ~edge
        r['TC2'] = {'obj': {'n': int(len(sel)), 'max_abs_interior': float(np.abs(cc - uu).max(1)[~edge].max()), 'mismatch': float(mis.mean()),
                            'ok': bool(mis.mean() <= 1e-4)}}
        sel = np.nonzero((rd['cls'] == 1) & (rd['pid'] >= 0))[0][:200000]
        P = mi.Point3f(*[F(np.ascontiguousarray(rd['p'][sel, k])) for k in range(3)]); PID = I32(rd['pid'][sel].astype(np.int32))
        ua = [rng.random(len(sel)).astype(np.float32) for _ in range(2)]
        ps, nn = ctx._probe_start_rect(P, PID, 1, 'S1', [F(x) for x in ua])
        cc = np.stack([np.asarray(x, np.float64) for x in ctx.rect_sub_coords(ps, PID)], 1); uu = np.stack(ua, 1).astype(np.float64)
        edge = np.minimum(uu, 1 - uu).min(1) < 1e-3
        mis = (np.abs(cc - uu).max(1) > 1e-3) & ~edge
        r['TC2']['room'] = {'n': int(len(sel)), 'mismatch': float(mis.mean()), 'ok': bool(mis.mean() <= 1e-4)}
        # ---------------------------------------------------------------- TC4
        av = [v for v in JC.variants(wl[0], np.zeros(ctx.n_slots1(), np.uint32), np.zeros(ctx.L.NRECT, np.uint32), True)
              if v[0] in ('c1_F', 'c2_F')]
        o1 = ctx.probe_reads_c(rd, av, SEED_PR, K=1)
        prm = mi.traverse(ctx.scene); keys = [kk for kk in prm.keys() if kk.endswith('emitter.radiance.value')]
        orig_r = {kk: type(prm[kk])(prm[kk]) for kk in keys}
        for kk in keys:
            prm[kk] = prm[kk] * 2.0
        prm.update()
        o2 = ctx.probe_reads_c(rd, av, SEED_PR, K=1)
        for kk in keys:
            prm[kk] = orig_r[kk]
        prm.update()
        r['TC4'] = {}
        for v in av:
            a, b = o1[v[0]]['img'].sum(), o2[v[0]]['img'].sum()
            rr = float(abs(b - 2 * a) / max(abs(2 * a), 1e-30))
            r['TC4'][v[0]] = {'rel': rr, 'ok': rr <= 1e-5}
        # ---------------------------------------------------------------- TC5
        s1 = ctx.slot_field(4, 77); s2 = ctx.slot_field(4, 77)
        det = bool(np.array_equal(s1['value'], s2['value']) and np.array_equal(s1['value_c1'], s2['value_c1'])
                   and np.array_equal(s1['valid'], s2['valid']))
        q1 = ctx.rect_field(2, 78); q2 = ctx.rect_field(2, 78)
        r['TC5'] = {'slot_field_determinism': {'ok': det}, 'rect_field_determinism': {'ok': bool(np.array_equal(q1['value'], q2['value']))},
                    'valid_frac': {'v': float(s1['valid'].mean()), 'ok': bool(s1['valid'].mean() > 0.5)},
                    'in_slot_frac_of_valid': float(s1['in_slot'].sum() / max(s1['valid'].sum(), 1))}
        # ---------------------------------------------------------------- TC6
        mom = ctx.ensure_moments(); full = mom['full']
        A4, on4 = ctx.moment_inverse(mom, (0, 1, 2, 3))
        okb = bool(np.allclose(mom['mu'][full], 0.5) and np.allclose(mom['sig'][full], np.eye(4) / 12) and np.allclose(A4[full], 12 * np.eye(4)))
        pc, sf_, wc = ctx.slot_centres(); ns = len(pc); per = 256
        s = np.repeat(np.arange(ns), per)
        uu_ = rng.random((ns * per, 4)).astype(np.float32)
        P = mi.Point3f(*[F(np.ascontiguousarray(pc[s, k], np.float32)) for k in range(3)])
        W = mi.Vector3f(*[F(np.ascontiguousarray(wc[s, k], np.float32)) for k in range(3)])
        ok, _, _ = ctx._valid_draw(P, W, U(sf_[s]), [F(np.ascontiguousarray(uu_[:, d])) for d in range(4)])
        okh = np.asarray(ok, bool)
        first = np.full(ns, -1); vi = np.nonzero(okh)[0]; first[s[vi[::-1]]] = vi[::-1]
        has = first >= 0
        rr_ = uu_[np.maximum(first, 0)][s]
        sl = U(s.astype(np.uint32))
        wv = np.asarray(ctx._w_obj([F(np.ascontiguousarray(uu_[:, d])) for d in range(4)], [F(np.ascontiguousarray(rr_[:, d])) for d in range(4)],
                                   sl, (0, 1, 2, 3)), np.float64)
        wb = TC.weight_np(uu_.astype(np.float64), rr_.astype(np.float64), (0, 1, 2, 3))
        dfull = float(np.abs(wv - wb)[full[s]].max()) if full.any() else 0.0
        use = okh & on4[s] & has[s] & (first[s] != np.arange(len(s)))
        x = wv[use] - 1.0
        m_, se_ = float(x.mean()), float(x.std() / np.sqrt(max(len(x), 1)))
        part = use & ~full[s]
        xb = wb[part] - 1.0
        r['TC6'] = {'box_moments_full_slots': {'n_full': int(full.sum()), 'ok': okb},
                    'box_weight_full_slots': {'max_abs': dfull, 'ok': dfull <= 1e-5},
                    'valid_set_weight_mean': {'mean_w_minus_1': m_, 'se': se_, 'n': int(len(x)), 'ok': abs(m_) <= max(4 * se_, 0.005)},
                    'box_weight_on_partial_slots_descriptive': {'mean_w_minus_1': float(xb.mean()) if len(xb) else None, 'n': int(len(xb)),
                                                                'n_partial_slots': int((~full).sum())},
                    'slots_without_term': int((~on4).sum())}
        del P, W, ok
        res[f'{wl}_{view}'] = r
        del ctx
    # ---------------------------------------------------------------- TC3 / TC5 (numpy)
    u = rng.random((100000, 4)); rr_ = rng.random((100000, 4))
    wj = TC._w([F(u[:, d].astype(np.float32)) for d in range(4)], [F(rr_[:, d].astype(np.float32)) for d in range(4)], (0, 1, 2, 3))
    d3 = float(np.abs(np.asarray(wj, np.float64) - TC.weight_np(u, rr_, (0, 1, 2, 3))).max())
    gl = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])          # 2-point Gauss-Legendre: exact for degree <= 3 per dim
    G = np.stack(np.meshgrid(*[gl] * 4, indexing='ij'), -1).reshape(-1, 4)
    errs = []
    for _ in range(20):
        a = rng.normal(); b = rng.normal(size=4); r0 = rng.random(4)
        est = np.mean(TC.weight_np(G, np.repeat(r0[None], len(G), 0), (0, 1, 2, 3)) * (a + G @ b))
        errs.append(abs(est - (a + r0 @ b)))
    zm = float(np.abs(np.mean(TC.weight_np(np.repeat(np.array([[0.3, 0.7, 0.1, 0.9]]), len(G), 0), G, (0, 1, 2, 3)) - 1)))
    res['TC3'] = {'drjit_vs_numpy': {'max_abs': d3, 'ok': d3 <= 1e-5}, 'linear_reproduction': {'max_abs': float(max(errs)), 'ok': max(errs) <= 1e-9},
                  'zero_mean': {'abs': zm, 'ok': zm <= 1e-12}}
    ns7, per7 = 400, 512                                                   # the real draw count per slot
    rng = np.random.default_rng(12397)                                     # dedicated stream: fixed before any GPU draw
    sl7 = np.repeat(np.arange(ns7), per7); u7 = rng.random((ns7 * per7, 4))
    v7 = u7[:, 2] > 0.2 + 0.4 * u7[:, 0] * (sl7 % 2)
    cnt7 = np.bincount(sl7[v7], minlength=ns7)
    mu7 = np.stack([np.bincount(sl7[v7], u7[v7, d], minlength=ns7) for d in range(4)], 1) / cnt7[:, None]
    du7 = u7[v7] - mu7[sl7[v7]]
    sig7 = np.stack([np.stack([np.bincount(sl7[v7], du7[:, d] * du7[:, e], minlength=ns7) for e in range(4)], 1) for d in range(4)], 1) / cnt7[:, None, None]
    A7 = np.linalg.inv(sig7)
    a7 = rng.normal(size=ns7); b7 = rng.normal(size=(ns7, 4))
    y7 = a7[sl7] + np.sum(b7[sl7] * u7, 1)
    bs7, g7, _ = TC.lin_fit(sl7, u7, v7, y7, ns7, mu7, A7)
    rep = float(np.abs(TC.lf_at(bs7, g7, mu7, sl7[v7], u7[v7]) - y7[v7]).max())
    yn = 0.05 + 0.5 * rng.normal(size=len(sl7))                           # many slots with a fitted L_F crossing zero
    pn = TC.nonneg_part(sl7, u7, v7, yn, ns7, mu7, A7, per7)
    res['TC7'] = {'linear_reproduction': {'max_abs': rep, 'ok': rep <= 1e-9},
                  'independent_values_excess': {'frac': pn['neg_integral_frac'], 'floor': pn['noise_floor_neg_integral_frac'],
                                                'ok': pn['noise_floor_neg_integral_frac'] > 0 and abs(pn['neg_integral_frac'] - pn['noise_floor_neg_integral_frac']) <= 0.02}}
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
