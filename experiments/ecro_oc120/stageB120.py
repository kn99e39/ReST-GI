"""WL120 (OCQ v1) Stage B contract tests (GPU).  Each test returns {'pass': bool, 'tol': ..., values...}; job_contract writes
ROOT/B/contract.json with every test and 'all_pass'.  Random exit states: uniform points on the object's own surface (Mitsuba
shape.sample_position), directions cosine-distributed about the surface normal.  Tolerances are fixed here, before any evidence.

  T1  branch enumeration vs the native dielectric BSDF sampled chain (Fresnel choice): per (state, branch) frequency vs tau / sum tau
      for branches with <= KSHALLOW internal reflections (max z <= 5.0 over p >= 1e-3); >= 98 % of the sampled chains exit on their
      enumerated branch ray within 1e-2 (max of origin m and direction rad; shares at 1e-4 / 1e-3 / 1e-2 reported); the aggregate branch
      mass over the states agrees (|enum - sampled| <= 5 SE + 1e-3 per branch); product of the radiance-mode weights == 1 (<= 1e-4).
      Development (dev chains 2026-12-06, not evidence): on the sphere and the slab every chain is identical (<= 2e-8); deep TIR chains in
      the faceted lens diverge chaotically between two float32 evaluations (facet-to-facet jumps), hence the share / aggregate form
  T2  energy: sum tau + resid + lost == 1 (<= 1e-5) on every valid state; lost <= 1e-7 of the total
  T3  sphere vs an independent float64 numpy analytic trace (Snell, unpolarised Fresnel), non-grazing states (|n.W| >= 0.1), branches
      R, TT, TRT, TR2T with tau > 1e-3: 99th percentiles origin <= 5e-3 m, direction <= 1e-2 rad, |d tau| <= 5e-3 (a precision
      characterisation: Mitsuba spawns every secondary ray ~1e-4 m off the surface; development: TT typically 0.15 mm / 1e-3 rad, IOR 1.05
      up to 2.7 mm at q99 near its critical angle; the reference estimator shares this traversal)
  T4  TIR: share of throughput on TIR-carrying branches (enumeration) vs the frequency of chains with a TIR (sampled), |d| <= 5 SE + 1e-3
  T5  index-matched (IOR 1.0): tau_R <= 1e-7, tau_TT >= 1 - 1e-6, TT direction == -W (<= 1e-3 rad), TT origin on the line (<= 1e-3 m:
      Mitsuba ray offsets; float32 refraction at grazing facets of the lens mesh: 2e-4 rad in development)
  T6  reciprocity: for every branch b <= T R^KREV T with tau >= 1e-3 of a non-grazing state (|n.W| >= 0.1) whose reverse state (the
      branch's exact exit point and exit direction) is non-grazing, the reverse state's same branch b (path reversal keeps the branch
      structure) returns to (P, W) within 1e-2 (point m / direction rad; shares at 1e-4 / 1e-3 / 1e-2 reported) for >= 98 % of the pairs,
      the 99th percentile of |d tau| <= 1e-2, and <= 1 % of the reverse states are invalid.  Development: the forward and the reverse
      traversal each spawn their rays ~1e-4 m off the surface, so a round trip on the sphere returns within 1e-3 for ~69 % and within 1e-2
      for 99.5 % of the pairs (slab: 3e-6)
  T7  rigid transforms (LZ_moved, LZ_rot): (a) zeroth-order map queries through to_obj / from_obj reproduce the canonical query within
      1e-5 for >= 99 % of the states (slot-boundary flips excepted; first-order maps amplify float32 coordinate differences by their
      finite-difference derivatives at branch discontinuities, so the plumbing is tested at order 0); (b) exact enumeration in the moved /
      rotated scene equals the transformed canonical enumeration (ray <= 1e-2, tau <= 1e-3) for >= 95 % of the (state, branch) pairs with
      tau > 1e-3 (near-critical TIR and deep chains on the faceted mesh are ill-conditioned)
  T8  zero input and superposition: OCQ reads with emitters {A}, {B}, {A, B} (an off emitter has radiance 0, geometry kept): per-pixel
      |I_AB - I_A - I_B| <= 1e-4 max |I_AB|; no emitter on: exactly 0
  T9  repeated entry: exact pre-image rays whose first hit is the (convex) object: share <= 1e-6
  T11 object-local state: a map built in the moved-pose scene equals the canonical map translated (origin <= 1e-3 m, direction <= 1e-2,
      tau <= 1e-2) for >= 99 % of the (slot, branch) entries (Mitsuba's pose-dependent ray offsets move near-grazing slot nodes by 1e-3)
  T12 interface side: exit states with W on the inner side of the normal are invalid (ok False); <= 0.5 % re-validated at sharp edges
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer120 as T  # noqa: E402
import corr120 as CR  # noqa: E402
import tracer_b as TB  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402
import lens_analytic_b as LA  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
Rng = TB.Rng
SHARE_T = (1e-4, 1e-3, 1e-2)   # T1 / T6 / T7 / T11 identity thresholds (max of origin m and direction rad) reported as shares
KREV = 2               # T6: branches with at most 2 internal reflections
KSHALLOW = 8           # T1 per-state frequency test: branches with at most 8 internal reflections (deeper TIR chains are chaotic)


def np3(v):
    dr.eval(v); dr.sync_thread()
    return np.stack([np.asarray(v.x, np.float64), np.asarray(v.y, np.float64), np.asarray(v.z, np.float64)], 1)


def npf(v):
    dr.eval(v); dr.sync_thread()
    return np.asarray(v, np.float64)


def obj_shape(ctx):
    return [s for s in ctx.scene.shapes() if s.id() == 'object'][0]


def random_states(ctx, n, seed):
    """n exit states (P, W) on the object's surface: uniform position, cosine direction about the normal."""
    rng = Rng(seed, n)
    sh = obj_shape(ctx)
    ps = sh.sample_position(0.0, rng.next_2d())
    nn = dr.normalize(ps.n)
    W = mi.Frame3f(nn).to_world(mi.warp.square_to_cosine_hemisphere(rng.next_2d()))
    W = dr.select(dr.dot(W, nn) > 1e-3, W, dr.normalize(W + nn * 0.01))
    return ps.p, W, nn


def sampled_chains(ctx, P, W, nrep, seed):
    """nrep native-BSDF chains per state: branch index (0 R, 1 + k), exit ray, TIR flag, weight product.  Lanes state-major."""
    n = dr.width(P)
    idx = dr.arange(U, n * nrep) // nrep
    Pr, Wr = dr.gather(mi.Point3f, P, idx), dr.gather(mi.Vector3f, W, idx)
    si, ok = CR.surface_hit(ctx.scene, ctx.obj, Pr, Wr)
    rng = Rng(seed, n * nrep); ctxb = mi.BSDFContext()
    inside = B_(False); br = dr.zeros(I32, n * nrep) - 1; k = dr.zeros(I32, n * nrep); tir = B_(False); wprod = mi.Color3f(1.0)
    eo = dr.zeros(mi.Point3f, n * nrep); ed = dr.zeros(mi.Vector3f, n * nrep)
    act = B_(ok)
    for it in range(CR.KMAX + 2):
        bsdf = si.bsdf()
        bs, bw = bsdf.sample(ctxb, si, rng.next_1d(), rng.next_2d(), act)
        refl = (bs.wo.z * si.wi.z) > 0
        wprod = dr.select(act, wprod * bw, wprod)
        tir = tir | (act & inside & refl & (bs.pdf > 0.999999))
        ray = si.spawn_ray(si.to_world(bs.wo))
        first = dr.eq(it, 0)
        # exits: external reflection at the first interaction, or a transmission from inside
        ex_r = act & ~inside & refl
        ex_t = act & inside & ~refl
        br = dr.select(ex_r, I32(0), dr.select(ex_t, k + 1, br))
        eo = dr.select(ex_r | ex_t, ray.o, eo); ed = dr.select(ex_r | ex_t, ray.d, ed)
        k = dr.select(act & inside & refl, k + 1, k)
        inside = dr.select(act & ~inside & ~refl, B_(True), inside)
        act = act & ~ex_r & ~ex_t
        si = ctx.scene.ray_intersect(ray, act)
        act = act & si.is_valid() & dr.eq(si.shape, ctx.obj)
        dr.schedule(si, act, inside, br, k, tir, wprod, eo, ed); dr.eval()
        if not dr.any(act):
            break
    return {'br': np.asarray(br, np.int64).reshape(n, nrep), 'o': np3(eo).reshape(n, nrep, 3), 'd': np3(ed).reshape(n, nrep, 3),
            'tir': np.asarray(tir, bool).reshape(n, nrep), 'w': np3(wprod)[:, 0].reshape(n, nrep), 'ok': np.asarray(ok, bool).reshape(n, nrep)}


def enum_np(ctx, P, W, kmax=CR.KMAX):
    b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W, kmax=kmax)
    nb = len(b['tau'])
    return {'ok': npf(b['ok']).astype(bool), 'tau': np.stack([npf(t) for t in b['tau']], 1), 'o': np.stack([np3(o) for o in b['org']], 1),
            'd': np.stack([np3(d) for d in b['dir']], 1), 'pt': np.stack([np3(q) for q in b['pt']], 1), 'tir': np.stack([npf(t).astype(bool) * np.ones(dr.width(P), bool) for t in b['tir']], 1),
            'resid': npf(b['resid']), 'lost': npf(b['lost']), 'nb': nb}


def ang(a, b):
    c = np.clip((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30), -1, 1)
    return np.arccos(c)


# ------------------------------------------------------------------------------------------------ tests
def t1_t2_t4(ctx, seed, n=256, nrep=4096):
    P, W, _ = random_states(ctx, n, seed)
    e = enum_np(ctx, P, W)
    s = sampled_chains(ctx, P, W, nrep, seed + 1)
    ok = e['ok']
    tot = e['tau'].sum(1)
    zmax = 0.0; worst = None
    for i in np.nonzero(ok)[0]:
        for b in range(min(e['nb'], 1 + KSHALLOW + 1)):          # R and T R^k T with k <= KSHALLOW (non-chaotic branches)
            p = e['tau'][i, b] / max(tot[i] + e['resid'][i], 1e-30)
            if p < 1e-3:
                continue
            f = float((s['br'][i] == b).mean())
            z = abs(f - p) / math.sqrt(p * (1 - p) / nrep + 1e-12)
            if z > zmax:
                zmax = z; worst = (int(i), int(b), p, f)
    # exit-ray identity of the sampled chains with their enumerated branch (chains within KMAX)
    devs = []; om, dm = 0.0, 0.0
    for i in np.nonzero(ok)[0]:
        bb = s['br'][i]; good = (bb >= 0) & (bb < e['nb'])
        if not good.any():
            continue
        do = np.abs(s['o'][i][good] - e['o'][i][bb[good]]).max(1); da = ang(s['d'][i][good], e['d'][i][bb[good]])
        devs.append(np.maximum(do, da)); om = max(om, float(do.max())); dm = max(dm, float(da.max()))
    devs = np.concatenate(devs) if devs else np.zeros(0)
    shares = {f'{t:g}': float((devs <= t).mean()) if len(devs) else 1.0 for t in SHARE_T}
    idf = shares['0.01']
    # aggregate branch mass over the states: enumeration vs sampled frequency
    he = (e['tau'] * ok[:, None]).sum(0) / max(ok.sum(), 1)
    nall = max(int((s['br'][ok] >= 0).sum()) + int((s['br'][ok] >= e['nb']).sum()), 1)
    hs = np.array([(s['br'][ok] == b).sum() for b in range(e['nb'])]) / nall
    agg = float(np.max(np.abs(he - hs) - (5 * np.sqrt(np.maximum(he * (1 - he), 0) / nall) + 1e-3)))
    wdev = float(np.abs(s['w'][s['br'] >= 0] - 1.0).max()) if (s['br'] >= 0).any() else 0.0
    t1 = {'pass': bool(zmax <= 5.0 and idf >= 0.98 and agg <= 0 and wdev <= 1e-4), 'z_max_shallow': zmax, 'worst': worst,
          'exit_identity_shares': shares, 'exit_origin_max_m': om, 'exit_dir_max_rad': dm, 'aggregate_mass_excess': agg,
          'weight_product_dev_max': wdev, 'chains_beyond_kmax': int((s['br'] >= e['nb']).sum()), 'states': int(ok.sum()),
          'chains_per_state': nrep}
    en = np.abs(tot + e['resid'] + e['lost'] - 1.0)[ok]
    t2 = {'pass': bool(en.max() <= 1e-5 and e['lost'][ok].sum() <= 1e-7 * ok.sum()), 'energy_dev_max': float(en.max()),
          'lost_sum': float(e['lost'][ok].sum()), 'resid_mean': float(e['resid'][ok].mean()), 'resid_max': float(e['resid'][ok].max())}
    # TIR share: enumeration (throughput on TIR-carrying branches) vs sampled (chains with a TIR)
    te = float((e['tau'] * e['tir']).sum(1)[ok].sum() / max(tot[ok].sum(), 1e-30))
    tsv = s['tir'][ok].mean(1)
    ts = float(tsv.mean()); se = float(tsv.std() / math.sqrt(max(len(tsv), 1)) + math.sqrt(max(ts * (1 - ts), 0) / (nrep * max(len(tsv), 1))))
    t4 = {'pass': bool(abs(te - ts) <= 5 * se + 1e-3), 'tir_share_enum': te, 'tir_freq_sampled': ts, 'se': se}
    return t1, t2, t4


def sphere_np(c, R, eta, P, W, kmax=CR.KMAX):
    """Independent float64 analytic trace of exit states (P, W) on a sphere (centre c, radius R, relative IOR eta)."""
    n0 = (P - c) / R
    out_o, out_d, out_t = [], [], []
    ci = (W * n0).sum(1)
    Fr, _ = LA.fresnel(np.abs(ci), eta)
    out_o.append(P); out_d.append(2 * ci[:, None] * n0 - W); out_t.append(Fr)
    # refraction into the sphere (backward ray arriving along -W)
    def refract(d, n, et):
        cosi = -(d * n).sum(1)
        k = 1 - et * et * (1 - cosi ** 2)
        return et * d + (et * cosi - np.sqrt(np.maximum(k, 0)))[:, None] * n, k < 0
    d, _ = refract(-W, n0, 1.0 / eta)
    p = P.copy(); tau = 1 - Fr
    for k in range(kmax):
        # next hit inside the sphere
        oc = p - c; b = (oc * d).sum(1); cc = (oc * oc).sum(1) - R * R
        t = -b + np.sqrt(np.maximum(b * b - cc, 0))
        p = p + t[:, None] * d
        n = (p - c) / R
        cosi = (d * n).sum(1)                      # > 0 inside going out
        Fk, _ = LA.fresnel(np.clip(cosi, 0.0, 1.0), 1.0 / eta)
        dout, tirm = refract(d, -n, eta)
        out_o.append(p.copy()); out_d.append(dout); out_t.append(np.where(tirm, 0.0, tau * (1 - Fk)))
        d = d - 2 * cosi[:, None] * n
        tau = tau * np.where(tirm, 1.0, Fk)
    return np.stack(out_o, 1), np.stack(out_d, 1), np.stack(out_t, 1)


def t3_sphere(ctx, seed, n=4096):
    P, W, _ = random_states(ctx, n, seed)
    e = enum_np(ctx, P, W)
    Pn, Wn = np3(P), np3(W)
    c = np.asarray(ctx.cfg['object']['c'], np.float64)
    o, d, t = sphere_np(c, C.R_SPH, ctx.ior, Pn, Wn)
    ok = e['ok']
    Nn = (Pn - c) / C.R_SPH
    nongraz = ok & (np.abs((Nn * Wn).sum(1)) >= 0.1)
    nb = min(o.shape[1], e['nb'], 4)                      # R and T R^k T, k <= 2
    sel = nongraz[:, None] & (e['tau'][:, :nb] > 1e-3)
    od = np.abs(e['o'][:, :nb] - o[:, :nb]).max(-1)[sel]; dd = ang(e['d'][:, :nb], d[:, :nb])[sel]
    td = np.abs(e['tau'][:, :nb] - t[:, :nb])[sel]
    q = lambda x: float(np.percentile(x, 99)) if len(x) else 0.0
    # Mitsuba spawns every secondary ray ~1e-4 m off the surface (float32 RayEpsilon x (1 + |p|)): the traversal shared with the
    # reference estimator departs from exact float64 optics by that offset propagated along the chords
    return {'pass': bool(q(od) <= 5e-3 and q(dd) <= 1e-2 and q(td) <= 5e-3), 'origin_q99_m': q(od), 'dir_q99_rad': q(dd),
            'tau_q99': q(td), 'origin_max_m': float(od.max()) if len(od) else 0.0, 'dir_max_rad': float(dd.max()) if len(dd) else 0.0,
            'tau_max': float(td.max()) if len(td) else 0.0, 'branches_checked': nb, 'states': int(nongraz.sum())}


def t5_null(ctx, seed, n=4096):
    P, W, _ = random_states(ctx, n, seed)
    e = enum_np(ctx, P, W)
    ok = e['ok']; Pn, Wn = np3(P), np3(W)
    tR = float(e['tau'][ok, 0].max()); tT = float(e['tau'][ok, 1].min())
    dm = float(ang(e['d'][ok, 1], -Wn[ok]).max())
    v = e['o'][ok, 1] - Pn[ok]
    perp = v - (v * (-Wn[ok])).sum(1)[:, None] * (-Wn[ok])
    lm = float(np.linalg.norm(perp, axis=1).max())
    return {'pass': bool(tR <= 1e-7 and tT >= 1 - 1e-6 and dm <= 1e-3 and lm <= 1e-3), 'tau_R_max': tR, 'tau_TT_min': tT,
            'dir_max_rad': dm, 'line_dev_max_m': lm}


def t6_reciprocity(ctx, seed, n=1024):
    P, W, nn = random_states(ctx, n, seed)
    e = enum_np(ctx, P, W)
    Pn, Wn, Nn = np3(P), np3(W), np3(nn)
    rows = []
    for b in range(min(e['nb'], 1 + KREV + 1)):          # R and T R^k T with k <= KREV (deep TIR chains are chaotic on the faceted lens)
        sel = e['ok'] & (e['tau'][:, b] >= 1e-3)
        if sel.sum() == 0:
            continue
        rows.append((b, np.nonzero(sel)[0]))
    devs, tdevs, unmatched = [], [], 0
    c = np.asarray(ctx.cfg['object']['c'], np.float64)
    for b, ii in rows:
        # the reverse state: the branch's exact exit point (no ray offset) and its exit direction
        Qs = mi.Point3f(*[F(e['pt'][ii, b, k]) for k in range(3)]); D = mi.Vector3f(*[F(e['d'][ii, b, k]) for k in range(3)])
        si = ctx.scene.ray_intersect(mi.Ray3f(Qs + D * 2e-3, -D))
        nq = np3(si.n); Dn = e['d'][ii, b]
        graz = np.abs((nq * Dn).sum(1)) < 0.1                  # near-grazing reverse states are excluded (ill-conditioned)
        r = enum_np(ctx, Qs, D)
        for jj, i in enumerate(ii):
            if graz[jj] or abs(float(Nn[i] @ Wn[i])) < 0.1:
                continue
            if not r['ok'][jj]:
                unmatched += 1; continue
            # path reversal keeps the branch structure (R -> R, T R^k T -> T R^k T): the reverse state's branch b must return to (P, W)
            devs.append(float(max(np.abs(r['pt'][jj, b] - Pn[i]).max(), ang(r['d'][jj, b][None], Wn[i][None])[0])))
            tdevs.append(float(abs(r['tau'][jj, b] - e['tau'][i, b])))
    devs, tdevs = np.array(devs), np.array(tdevs)
    sh = {f'{t:g}': float(((devs <= t) & (tdevs <= 10 * t)).mean()) if len(devs) else 1.0 for t in SHARE_T}
    tq = float(np.percentile(tdevs, 99)) if len(tdevs) else 0.0
    return {'pass': bool(sh['0.01'] >= 0.98 and tq <= 1e-2 and unmatched <= 0.01 * max(len(devs), 1)), 'identity_shares': sh,
            'ray_dev_q99': float(np.percentile(devs, 99)) if len(devs) else 0.0, 'tau_dev_q99': float(np.percentile(tdevs, 99)) if len(tdevs) else 0.0,
            'checked': int(len(devs)), 'unmatched_reverse_states': unmatched}


def t7_rigid(root, seed):
    import jobs120 as J
    out = {}
    ctx_c = T.Ctx120(J.cfg_of('LZ'), 'V0', 32, root=J.lens_dir(root))
    cm = CR.CorrMap(ctx_c, ctx_c.ior, 1, 4, order=0)       # zeroth order: tests the transform plumbing without derivative amplification
    P, W, _ = random_states(ctx_c, 2048, seed)
    b = CR.enumerate_branches(ctx_c.scene, ctx_c.obj, ctx_c.ior, P, W)
    surf = ctx_c.lens_face(CR.surface_hit(ctx_c.scene, ctx_c.obj, P, W)[0])
    o0, d0, t0 = cm.query(P, W, surf)
    for fix in ('LZ_moved', 'LZ_rot'):
        ctx_p = T.Ctx120(J.cfg_of(fix), 'V0', 32, root=J.lens_dir(root))
        to_obj, from_obj = J.pose_transform(fix)
        P1, W1 = from_obj(P, W)
        o1, d1, t1 = cm.query(P1, W1, surf, to_obj, from_obj)
        qdev = np.zeros(dr.width(P))
        for j in range(len(o0)):
            ob, db = to_obj(o1[j], d1[j])
            live = (npf(t1[j]) > 1e-6) | (npf(t0[j]) > 1e-6)              # a branch with tau 0 carries no ray (its direction is undefined)
            dv = np.maximum(np.maximum(np.abs(np3(ob) - np3(o0[j])).max(1), ang(np3(db), np3(d0[j]))), np.abs(npf(t1[j]) - npf(t0[j])))
            qdev = np.maximum(qdev, np.where(live, dv, 0.0))
        e1 = CR.enumerate_branches(ctx_p.scene, ctx_p.obj, ctx_p.ior, P1, W1)
        okb = npf(b['ok']).astype(bool) & npf(e1['ok']).astype(bool)
        good, tot_ = 0, 0; em, et = 0.0, 0.0
        for j in range(len(b['tau'])):
            ta, tb = npf(b['tau'][j]), npf(e1['tau'][j])
            sig = okb & ((ta > 1e-3) | (tb > 1e-3))
            if not sig.any():
                continue
            ob, db = to_obj(e1['org'][j], e1['dir'][j])
            rd = (np.abs(np3(ob) - np3(b['org'][j])).max(1) + ang(np3(db), np3(b['dir'][j])))[sig]
            tdv = np.abs(ta - tb)[sig]
            good += int(((rd <= 1e-2) & (tdv <= 1e-3)).sum()); tot_ += int(sig.sum())
            em = max(em, float(rd.max())); et = max(et, float(tdv.max()))
        qs = float((qdev[npf(b['ok']).astype(bool)] <= 1e-5).mean()); es = good / max(tot_, 1)
        # a map query is piecewise first-order per slot: a transformed point on a slot boundary may fall into the neighbour slot; an
        # exact branch near the critical angle or deep in a TIR chain on the faceted lens is ill-conditioned (float32 facets differ by
        # rounding between the canonical and the transformed mesh): identity is required for >= 99 % of the states / branches
        out[fix] = {'map_query_identity_share': qs, 'map_query_dev_max': float(qdev.max()), 'exact_identity_share': es,
                    'exact_ray_dev_max': em, 'exact_tau_dev_max': et, 'pass': bool(qs >= 0.99 and es >= 0.95)}
    out['pass'] = all(v['pass'] for v in out.values())
    return out


def t8_superposition(root, seed, spp=8):
    import jobs120 as J
    base = J.cfg_of('S')
    la = base['lights'][0]; lb = C.c2_lights(160)[130]
    cfgs = {'AB': [la, lb], 'A': [la, dict(lb, L=0.0)], 'B': [dict(la, L=0.0), lb], 'none': [dict(la, L=0.0), dict(lb, L=0.0)]}
    imgs = {}
    reads = None
    for key, ls in cfgs.items():
        cfg = dict(base); cfg['lights'] = ls
        ctx = T.Ctx120(cfg, 'V0', 64, root=J.lens_dir(root))
        if reads is None:
            reads = ctx.camera_b(spp, seed, record='c2', chunk=spp)['reads']
        oc, _, _ = ctx.ocq_reads(reads, seed + 5, K=2, levels=(1,), maps=(), pt=False)
        imgs[key] = oc['ocq_x']['img'].sum((2, 3)) + oc['ocq_S1']['img'].sum((2, 3))
    scale = float(np.abs(imgs['AB']).max())
    dev = float(np.abs(imgs['AB'] - imgs['A'] - imgs['B']).max())
    return {'pass': bool(dev <= 1e-4 * scale and float(np.abs(imgs['none']).max()) == 0.0), 'superposition_dev_rel': dev / max(scale, 1e-30),
            'zero_input_max': float(np.abs(imgs['none']).max()), 'reads': int(len(reads['pix']))}


def t9_reentry(ctx, seed, n=8192):
    P, W, _ = random_states(ctx, n, seed)
    b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
    hits = 0.0; tot = 0.0
    for j in range(len(b['tau'])):
        t = b['tau'][j]
        si = ctx.scene.ray_intersect(mi.Ray3f(b['org'][j], b['dir'][j]), b['ok'] & (t > 0))
        on = si.is_valid() & dr.eq(si.shape, ctx.obj)
        hits += float(npf(dr.select(on, t, 0.0)).sum()); tot += float(npf(dr.select(b['ok'], t, 0.0)).sum())
    return {'pass': bool(hits <= 1e-6 * max(tot, 1e-30)), 'reentry_share': hits / max(tot, 1e-30)}


def t11_state(root):
    import jobs120 as J
    ctx_c = T.Ctx120(J.cfg_of('S'), 'V0', 32, root=J.lens_dir(root)); ctx_m = T.Ctx120(J.cfg_of('S_moved'), 'V0', 32, root=J.lens_dir(root))
    a = CR.CorrMap(ctx_c, ctx_c.ior, 1, 4, order=0); b = CR.CorrMap(ctx_m, ctx_m.ior, 1, 4, order=0)
    dc = np.asarray(J.cfg_of('S_moved')['object']['c']) - np.asarray(J.cfg_of('S')['object']['c'])
    va, vb = a.V0.astype(np.float64), b.V0.astype(np.float64)
    valid = (va[..., 6] > 1e-6) | (vb[..., 6] > 1e-6)
    od = np.abs(vb[..., :3] - va[..., :3] - dc).max(-1); dd = np.abs(vb[..., 3:6] - va[..., 3:6]).max(-1); td = np.abs(vb[..., 6] - va[..., 6])
    ok = (od <= 1e-3) & (dd <= 1e-2) & (td <= 1e-2)
    share = float(ok[valid].mean())
    return {'pass': bool(share >= 0.99), 'identity_share': share, 'origin_dev_max_m': float(od[valid].max()),
            'dir_dev_max': float(dd[valid].max()), 'tau_dev_max': float(td[valid].max())}


def t12_side(ctx, seed, n=1024):
    P, W, nn = random_states(ctx, n, seed)
    b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, -W)
    bad = int(npf(b['ok']).astype(bool).sum())
    # a state at a sharp edge (lens cap / rim, slab corners) can be re-validated through the adjacent face: <= 0.5 % tolerated
    return {'pass': bad <= 0.005 * n, 'valid_inner_states': bad, 'states': n}


FIX_GROUP = {'S': 'sphere', 'S105': 'sphere', 'M': 'sphere', 'LZ': 'lens', 'LZ_rot': 'lens', 'LZ_M': 'lens', 'L': 'slab'}
TEST_GROUP = {'T7': 'lens', 'T8': 'sphere', 'T11': 'sphere'}     # T7: LZ_moved / LZ_rot; T8: sphere scene; T11: S / S_moved maps


def test_groups(tests):
    """Test keys 'T<n>_<fixture>' (or T7 / T8 / T11) -> {'sphere': [...], 'lens': [...], 'slab': [...]}."""
    g = {'sphere': [], 'lens': [], 'slab': []}
    for k in tests:
        grp = TEST_GROUP.get(k) or FIX_GROUP.get(k.split('_', 1)[1] if '_' in k else '')
        if grp:
            g[grp].append(k)
    return g


def job_contract(root, seed):
    import jobs120 as J
    out = Path(root) / 'B' / 'contract.json'
    if out.exists():
        return
    t0 = time.perf_counter()
    R = {}
    for fix in ('S', 'S105', 'LZ', 'L', 'LZ_rot'):
        ctx = T.Ctx120(J.cfg_of(fix), 'V0', 32, root=J.lens_dir(root))
        t1, t2, t4 = t1_t2_t4(ctx, seed + J.crc(fix) % 997)
        R[f'T1_{fix}'], R[f'T2_{fix}'], R[f'T4_{fix}'] = t1, t2, t4
        R[f'T6_{fix}'] = t6_reciprocity(ctx, seed + 11 + J.crc(fix) % 997)
        R[f'T9_{fix}'] = t9_reentry(ctx, seed + 13 + J.crc(fix) % 997)
        R[f'T12_{fix}'] = t12_side(ctx, seed + 17 + J.crc(fix) % 997)
        if fix in ('S', 'S105'):
            R[f'T3_{fix}'] = t3_sphere(ctx, seed + 19 + J.crc(fix) % 997)
    for fix in ('M', 'LZ_M'):
        ctx = T.Ctx120(J.cfg_of(fix), 'V0', 32, root=J.lens_dir(root))
        R[f'T5_{fix}'] = t5_null(ctx, seed + 23 + J.crc(fix) % 997)
    R['T7'] = t7_rigid(root, seed + 29)
    R['T8'] = t8_superposition(root, seed + 31)
    R['T11'] = t11_state(root)
    # per-object groups (descriptive: every test gates the one candidate through all_pass, STOP_B)
    tests = [k for k, v in R.items() if isinstance(v, dict) and 'pass' in v]
    groups = test_groups(tests)
    R['groups'] = groups
    for g, ks in groups.items():
        R[f'pass_{g}'] = bool(ks) and all(R[k]['pass'] for k in ks)
    R['all_pass'] = all(R[k]['pass'] for k in tests)
    R['seconds'] = time.perf_counter() - t0
    J.jdump(R, out)
    print('contract all_pass', R['all_pass'], {k: R[k]['pass'] for k in tests}, flush=True)
