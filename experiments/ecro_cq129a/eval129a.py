"""WL129A frozen evaluation of one case (protocol cq129a_v1): python eval129a.py OUTDIR CASE

Arms: B1-Historical (ctx129.Ctx129 kind 'B1', unchanged), B1-Q (b1q129a.CtxQ), B0 (moduleG129.b0_report, identity control only).
A1 is archived and not run.

Per case:
  addressing      the WL129 piece-interior round trip exactly (contracts129 / diagI_129a), the exact rational re-clip of every
                  disagreeing piece (diagI_exact129a), the GPU/CPU lookup check of the historical lookup (stageA129) and of B1-Q's
                  explicit lookup, and the CSA CPU float64 reference at every evaluated pose
  per edit step   (the WL129 Module G edits; R1: fixQ129a.EDITS)
    identity        N, patch ids / objects / sides, area, frame transport, B0 control
    correspondence  the WL129 posed barycentric check exactly (moduleG129.posed_geometry_check) and the replacement physical
                    correspondence criterion (distance to the exact float64 posed triangle; distance to the renderer's float32
                    triangle against that triangle's own vertex rounding)
    states          full H and full Q at the pose (Q with coincidence tables from a full detection), same-process repeats
    rules           WL129 frozen rule (reported), legit rule (pre-update information only) T_prev->T_cur on the reconstructed
                    chain state and T0->T_cur on the T0 state; coverage, selectivity
    reconstruction  consecutive chain (legit-invalid records recomputed with the incrementally updated coincidence tables) and
                    T0-relative reconstruction against the full rebuild: record-exact and operator-numeric equivalence
    stability       changes of records outside the geometric dependency set (unexplained), mechanism class for H
  return          a step whose poses are bitwise identity is a return-to-T0 test (record-exact; B1-Q also the residual flag); an
                  edit ending only near identity (floating-point sums / rotation products) gets a descriptive comparison with
                  T0; after every edit the poses are reset to identity, and after all edits a final T0 evaluation is a
                  return-to-T0 test
  hashes          record hashes for the cross-process comparison (repro129a.py)
Record canonical form: hit, bin on hit records (255 on non-hit records: the WL129 bin of a non-hit record is not part of the
relation; it is computed from patch 0's frame), seg. B1-Q persistent flag: bit 2 (residual); bits 0, 1, 3 are diagnostics of
one evaluation (bit 1 depends on which tied primitive the acceleration structure reports).
"""
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

import cq129a as Q
import b1q129a as BQ
import carrier129 as C
import coincide129a as CO
import ctx129 as X
import diagI_129a as DI
import diagI_exact129a as DE
import diagII_129a as D2
import inval129a as IV
import moduleG129 as G
import stageA129 as SA

mi, dr = X.mi, X.dr
P = X.P
K = P.S.K
NB = 64
HERE = Path(__file__).resolve().parent
PROT = json.load(open(HERE / 'protocol' / 'cq129a.json', encoding='utf8'))
CFG = PROT['constants']
EPS64 = float(np.finfo(np.float64).eps)


# ------------------------------------------------------------------ helpers
def edits_for(case):
    if case == 'R1':
        import fixQ129a as FQ
        return FQ.EDITS
    return G.PROTO['moduleG']['edits'][case]


def canon(st):
    hit, bn, seg = st[0], st[1], st[2]
    return hit, np.where(hit >= 0, bn, 255).astype(np.uint8), seg


def rec_hash(st, flags=None):
    m = hashlib.sha256()
    for a in canon(st):
        m.update(np.ascontiguousarray(a).tobytes())
    if flags is not None:
        m.update(np.ascontiguousarray((flags & 4).astype(np.uint8)).tobytes())
    return m.hexdigest()


def tab_hash(tab, pairs=None):
    m = hashlib.sha256()
    for k in ('PAREA', 'PN', 'POBJ', 'PSIDE', 'T_V0', 'T_E1', 'T_E2', 'T_TRI'):
        m.update(np.ascontiguousarray(getattr(tab, k)).tobytes())
    if pairs is not None:
        m.update(np.ascontiguousarray(np.asarray(pairs, np.int64)).tobytes())
    return m.hexdigest()


def response(st, L):
    """Operator-numeric probe: per sender patch, mean over its K records of L[receiver, bin] (0 for non-hit)."""
    hit, bn, _ = canon(st)
    h = hit.astype(np.int64)
    v = np.where(h >= 0, L[np.maximum(h, 0), np.minimum(bn, NB - 1)], 0.0)
    return np.bincount(np.arange(len(h)) // K, weights=v, minlength=len(h) // K) / K


def compare(a, b, L):
    ha, ba, sa = canon(a); hb, bb, sb = canon(b)
    ya, yb = response(a, L), response(b, L)
    return {'record_exact': bool(np.array_equal(ha, hb) and np.array_equal(ba, bb) and np.array_equal(sa, sb)),
            'hit_equal': bool(np.array_equal(ha, hb)), 'bin_on_hit_equal': bool(np.array_equal(ba, bb)),
            'seg_equal': bool(np.array_equal(sa, sb)), 'records_diff': int(IV.changed(ha, ba, hb, bb).sum()),
            'seg_maxabs': float(np.max(np.abs(sa.astype(np.float64) - sb))),
            'operator_maxabs': float(np.max(np.abs(ya - yb))), 'operator_equal': bool(np.array_equal(ya, yb)),
            'operator_rel_l1': float(np.abs(ya - yb).sum() / max(np.abs(yb).sum(), 1e-300))}


def qh_classes(Qs, Hs, tab):
    """Descriptive: how B1-Q's records differ from B1-Historical's at the same pose."""
    hq, bq, sq = canon(Qs); hh, bh, sh = canon(Hs)
    d = IV.changed(hh, bh, hq, bq)
    q, h = hq.astype(np.int64), hh.astype(np.int64)
    both = d & (q >= 0) & (h >= 0)
    same_obj = both & (tab.POBJ[np.maximum(q, 0)] == tab.POBJ[np.maximum(h, 0)])
    return {'differ': int(d.sum()), 'H_miss_Q_hit': int((d & (h < 0) & (q >= 0)).sum()),
            'H_hit_Q_miss': int((d & (h >= 0) & (q < 0)).sum()), 'same_patch_bin_differs': int((both & (q == h)).sum()),
            'different_patch_same_object': int((same_obj & (q != h)).sum()),
            'different_object': int((both & ~same_obj).sum()),
            'same_side_as_H': int((both & (tab.PSIDE[np.maximum(q, 0)] == tab.PSIDE[np.maximum(h, 0)])).sum()),
            'seg_differs_records_same': int((~d & np.any(sq != sh, 1)).sum())}


def splice(prev, idx, part, nfields):
    out = [a.copy() for a in prev[:nfields]]
    for a, b in zip(out, part[:nfields]):
        a[idx] = b
    return out


def is_identity(poses):
    return all(np.array_equal(R, np.eye(3)) and not np.any(t) for R, t in poses)


# ------------------------------------------------------------------ lookup checks
def q_lookup_check(ctx, carrier, n, seed):
    """B1-Q's explicit lookup (CtxQ._lookup) vs the historical GPU lookup (patch_of) vs the CPU reference, on the rays of
    stageA129.gpu_lookup_check (same generator and seed)."""
    rng = mi.PCG32(size=n, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
    pid = P.U(np.random.default_rng(seed).integers(0, ctx.N, n).astype(np.uint32))
    p, nn, _ = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
    d = mi.Frame3f(nn).to_world(mi.warp.square_to_cosine_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32())))
    si = ctx.scene.ray_intersect(mi.Ray3f(p + nn * 1e-4, d))
    sid = ctx.shape_id(si)
    hv = si.is_valid()
    gp, front = ctx.patch_of(si, sid, -d)
    gid = dr.gather(P.U, ctx.FOFF, sid, hv) + si.prim_index
    x = ctx.to_object(sid, si.p)
    gq = ctx._lookup(sid, gid, x, front, hv)
    vals = [hv, sid, si.prim_index, x.x, x.y, x.z, front, gp, gq]
    dr.eval(vals); dr.sync_thread()
    v = [np.asarray(a) for a in vals]
    ok = v[0].astype(bool)
    oid = v[1][ok].astype(np.int64); tri = v[2][ok].astype(np.int64)
    xo = np.stack([v[3][ok], v[4][ok], v[5][ok]], 1).astype(np.float64)
    cpu = carrier.lookup_np(ctx.objs, oid, tri, xo, v[6][ok].astype(bool))
    gh = v[7][ok].astype(np.int64); gq_ = v[8][ok].astype(np.int64)
    return {'rays': int(n), 'hits': int(ok.sum()), 'explicit_vs_historical_disagree': int((gq_ != gh).sum()),
            'explicit_vs_cpu_disagree': int((gq_ != cpu).sum()), 'agree': float(np.mean(gq_ == cpu))}


# ------------------------------------------------------------------ CSA CPU reference
def _tri_test(V, o, w):
    """Returns (edge-line distance (1e30 if degenerate / parallel), plane distance t, |den|, facing)."""
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    e1, e2 = b - a, c - a
    n = np.cross(e1, e2); nl = np.linalg.norm(n, axis=1)
    n = n * np.where(nl > 0, 1.0 / np.where(nl > 0, nl, 1.0), 0.0)[:, None]
    den = (n * w).sum(1)
    t = ((a - o) * n).sum(1) / np.where(np.abs(den) > 1e-12, den, 1.0)
    q = o + w * t[:, None]
    dmin = None
    for p_, r_ in ((a, b), (b, c), (c, a)):
        e = r_ - p_; el = np.linalg.norm(e, axis=1)
        sd = (np.cross(e, q - p_) * n).sum(1) / np.where(el > 0, el, 1.0)
        dmin = sd if dmin is None else np.minimum(dmin, sd)
    ok = (nl > 0) & (np.abs(den) > 1e-12)
    return np.where(ok, np.maximum(-dmin, 0.0), 1e30), t, np.abs(den), den < 0


def csa_reference(ctxQ, carrier, objs, co, idx, chunk=1 << 21):
    """CPU float64 replay of CSA on records idx (reported primitive with coincident partners). Compares canonical primitive,
    candidate count, residual and canonical address with the GPU. A disagreement is excused only if some candidate's distance
    lies within the margin of EPS_X, margin = csa_margin_m * (1 + |t|) / max(|den|, 1e-6) (float64 operation order of the two
    implementations, amplified on grazing rays); excused counts are reported."""
    BIG = np.uint64(0xFFFFFFFF)
    m0 = float(CFG['csa_margin_m'])
    keys = ['gid', 'canon', 'npass', 'have', 'wx', 'wy', 'wz', 'sid_c', 'xcx', 'xcy', 'xcz', 'front_c', 'ph_c']
    tot = dict(records=0, canon_disagree=0, canon_disagree_in_margin=0, npass_disagree=0, npass_disagree_in_margin=0,
               resid_disagree=0, resid_disagree_in_margin=0, address_checked=0, address_disagree=0, ties=0, residual=0)
    off = C.B1.tab_tri_offset(objs)
    for c0 in range(0, len(idx), chunk):
        ii = idx[c0:c0 + chunk]
        hit, bn, seg, fl, e = ctxQ.state_rays_q(ii, ext=keys)
        o = np.stack([e['ox'], e['oy'], e['oz']], 1).astype(np.float64)
        w = np.stack([e['wx'], e['wy'], e['wz']], 1).astype(np.float64)
        gid = e['gid'].astype(np.int64)
        ci = co.CIDX_np[gid]
        assert np.all(ci >= 0)
        d_r, t_r, den_r, _ = _tri_test(co.V[ci], o, w)
        pass_r = d_r <= co.eps_x
        near = np.abs(d_r - co.eps_x) <= m0 * (1 + np.abs(t_r)) / np.maximum(den_r, 1e-6)
        npass = np.zeros(len(ii), np.int64)
        bestk = np.full(len(ii), BIG); bestg = np.full(len(ii), BIG)
        comp = co.COMP_np[ci]; po = co.COFF_np[comp]; cnt = co.CCNT_np[comp]
        for j in range(co.MAXC):
            act = j < cnt
            pc = np.where(act, co.CMEM_np[np.minimum(po + j, len(co.CMEM_np) - 1)], 0)
            d_c, t_c, den_c, fac = _tri_test(co.V[pc], o, w)
            pass_c = act & (d_c <= co.eps_x)
            near |= act & (np.abs(d_c - co.eps_x) <= m0 * (1 + np.abs(t_c)) / np.maximum(den_c, 1e-6))
            npass += pass_c
            g_c = co.tris[pc].astype(np.uint64)
            k_c = g_c + np.where(fac, np.uint64(0), np.uint64(0x80000000))
            take = pass_c & (k_c < bestk)
            bestk = np.where(take, k_c, bestk); bestg = np.where(take, g_c, bestg)
        resid = ~pass_r
        have = (bestg != BIG) & ((npass >= 2) | resid)
        canon_cpu = np.where(have, bestg, gid.astype(np.uint64)).astype(np.int64)
        cd = canon_cpu != e['canon'].astype(np.int64)
        nd = npass != e['npass'].astype(np.int64)
        rd = resid != ((fl & 4) > 0)
        tot['records'] += len(ii)
        tot['canon_disagree'] += int(cd.sum()); tot['canon_disagree_in_margin'] += int((cd & near).sum())
        tot['npass_disagree'] += int(nd.sum()); tot['npass_disagree_in_margin'] += int((nd & near).sum())
        tot['resid_disagree'] += int(rd.sum()); tot['resid_disagree_in_margin'] += int((rd & near).sum())
        tot['ties'] += int((npass >= 2).sum()); tot['residual'] += int(resid.sum())
        # canonical address: CPU lookup at the GPU's canonical object-frame point (same float32 input as the GPU lookup)
        hv = e['have'].astype(bool)
        if hv.any():
            sc_ = e['sid_c'][hv].astype(np.int64)
            tl = e['canon'][hv].astype(np.int64) - off[sc_]
            xo = np.stack([e['xcx'][hv], e['xcy'][hv], e['xcz'][hv]], 1).astype(np.float64)
            cpu = carrier.lookup_np(objs, sc_, tl, xo, e['front_c'][hv].astype(bool))
            tot['address_checked'] += int(hv.sum())
            tot['address_disagree'] += int((cpu != e['ph_c'][hv].astype(np.int64)).sum())
    tot['canon_disagree_outside_margin'] = tot['canon_disagree'] - tot['canon_disagree_in_margin']
    tot['npass_disagree_outside_margin'] = tot['npass_disagree'] - tot['npass_disagree_in_margin']
    tot['resid_disagree_outside_margin'] = tot['resid_disagree'] - tot['resid_disagree_in_margin']
    return tot


# ------------------------------------------------------------------ correspondence (replacement criterion)
def _fr(v):
    return tuple(Fraction(float(x)) for x in v)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def dist2_exact(Pp, A, B, Cc):
    """Squared distance point-triangle in exact rational arithmetic (Ericson's region classification; exact, so valid for any
    triangle shape including needles)."""
    ab, ac, ap = _sub(B, A), _sub(Cc, A), _sub(Pp, A)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return _dot(ap, ap)
    bp = _sub(Pp, B); d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return _dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3); q = _sub(ap, tuple(v * x for x in ab))
        return _dot(q, q)
    cp = _sub(Pp, Cc); d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return _dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6); q = _sub(ap, tuple(w * x for x in ac))
        return _dot(q, q)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); bc = _sub(Cc, B); q = _sub(bp, tuple(w * x for x in bc))
        return _dot(q, q)
    den = va + vb + vc
    v, w = vb / den, vc / den
    q = _sub(ap, tuple(v * x + w * y for x, y in zip(ab, ac)))
    return _dot(q, q)


def _posed_exact(R, t, v):
    """R v + t in exact rational arithmetic (R, t, v as their float64 values)."""
    Rf = [[Fraction(float(R[i, j])) for j in range(3)] for i in range(3)]
    tf = _fr(t); vf = _fr(v)
    return tuple(Rf[i][0] * vf[0] + Rf[i][1] * vf[1] + Rf[i][2] * vf[2] + tf[i] for i in range(3))


def _exact_chunk(args):
    R, t, Pv, Vo, V3 = args
    out = np.zeros((len(Pv), 3))
    for i in range(len(Pv)):
        Pe = _fr(Pv[i])
        Te = [_posed_exact(R, t, Vo[i, j]) if R is not None else _fr(Vo[i, j]) for j in range(3)]
        T3 = [_fr(V3[i, j]) for j in range(3)]
        out[i, 0] = float(dist2_exact(Pe, *Te)) ** 0.5
        out[i, 1] = float(dist2_exact(Pe, *T3)) ** 0.5
        out[i, 2] = max(float(_dot(_sub(a, b), _sub(a, b))) ** 0.5 for a, b in zip(T3, Te))
    return out


_POOL = None


def exact_many(R, t, Pv, Vo, V3, chunk=2000):
    """Exact distances for many vertices: (to the exactly posed triangle, to the renderer triangle, renderer vertex rounding).
    Chunks run in a process pool (fork) of corr_workers processes."""
    global _POOL
    jobs = [(R, t, Pv[a:a + chunk], Vo[a:a + chunk], V3[a:a + chunk]) for a in range(0, len(Pv), chunk)]
    if len(jobs) > 1 and int(CFG['corr_workers']) > 1:
        if _POOL is None:
            import multiprocessing as mp
            _POOL = mp.get_context('fork').Pool(int(CFG['corr_workers']))
        res = _POOL.map(_exact_chunk, jobs)
    else:
        res = [_exact_chunk(j) for j in jobs]
    out = np.concatenate(res)
    return out[:, 0], out[:, 1], out[:, 2]


def correspondence(objs, tab, poses, poser):
    """Every piece vertex P (the carrier's posed table, float64) at the pose:
      (a) distance to the exactly posed source triangle (R v + t in exact rational arithmetic) <= c eps64 s
      (b) distance to the renderer's float32 posed triangle <= r + c eps64 s, r = the largest distance of that triangle's float32
          vertices from the exactly posed ones (0 for an object the renderer holds as loaded)
    s = max(1, largest absolute coordinate of the posed triangle and the vertex). Screening in float64 (Ericson closest point);
    every vertex whose float64 ratio exceeds csa-independent screen_ratio, or whose triangle aspect (longest edge^2 / 2 area)
    exceeds screen_aspect, is evaluated in exact rational arithmetic, and the exact value decides."""
    c = float(CFG['corr_c'])
    scr_ratio, scr_aspect = float(CFG['corr_screen_ratio']), float(CFG['corr_screen_aspect'])
    tri_off = C.B1.tab_tri_offset(objs)
    tab_w = C.transform_tables(tab, objs, poses)
    oid = np.searchsorted(tri_off, tab_w.T_TRI, side='right') - 1
    rep = dict(vertices=0, exact_evaluated=0, fail_exact=0, fail_renderer=0, max_ratio_exact=0.0, max_ratio_renderer=0.0,
               max_dist_exact_m=0.0, max_dist_renderer_m=0.0, max_vertex_rounding_m=0.0, float64_screen_fail_exact=0,
               float64_screen_fail_renderer=0, worst=[])
    for k, o in enumerate(objs):
        m = np.nonzero(oid == k)[0]
        if not len(m):
            continue
        R, t = poses[k]
        moved = not (np.array_equal(R, np.eye(3)) and not np.any(t))
        V64 = o.V @ R.T + t if moved else o.V
        kp = poser.keys[k][0]
        V32 = np.asarray(poser.params[kp], np.float64).reshape(-1, 3) if kp is not None else o.V
        F = o.F[tab_w.T_TRI[m] - tri_off[k]]
        A64, B64, C64 = V64[F[:, 0]], V64[F[:, 1]], V64[F[:, 2]]
        A32, B32, C32 = V32[F[:, 0]], V32[F[:, 1]], V32[F[:, 2]]
        r = np.max(np.linalg.norm(V32[F] - V64[F], axis=2), 1)
        smax = np.max(np.abs(V64[F]), axis=(1, 2))
        el = np.stack([np.linalg.norm(B64 - A64, axis=1), np.linalg.norm(C64 - B64, axis=1), np.linalg.norm(A64 - C64, axis=1)], 1)
        ar2 = np.linalg.norm(np.cross(B64 - A64, C64 - A64), axis=1)
        aspect = el.max(1) ** 2 / np.maximum(ar2, 1e-300)
        for Pv in (tab_w.T_V0[m], tab_w.T_V0[m] + tab_w.T_E1[m], tab_w.T_V0[m] + tab_w.T_E2[m]):
            s = np.maximum(1.0, np.maximum(smax, np.max(np.abs(Pv), 1)))
            d64 = D2.closest_on_tri(A64, B64, C64, Pv)
            d32 = D2.closest_on_tri(A32, B32, C32, Pv)
            rr = r.copy()
            tol64 = c * EPS64 * s; tol32 = rr + c * EPS64 * s
            rep['float64_screen_fail_exact'] += int((d64 > tol64).sum())
            rep['float64_screen_fail_renderer'] += int((d32 > tol32).sum())
            sel = np.nonzero((d64 / tol64 > scr_ratio) | (d32 / tol32 > scr_ratio) | (aspect > scr_aspect))[0]
            if len(sel):
                e64, e32, err = exact_many(R if moved else None, t if moved else None, Pv[sel], o.V[F[sel]], V32[F[sel]])
                d64[sel], d32[sel], rr[sel] = e64, e32, err
            tol32 = rr + c * EPS64 * s
            rep['exact_evaluated'] += int(len(sel))
            rep['max_vertex_rounding_m'] = max(rep['max_vertex_rounding_m'], float(rr.max()))
            rep['vertices'] += len(m)
            fe, frd = d64 > tol64, d32 > tol32
            rep['fail_exact'] += int(fe.sum()); rep['fail_renderer'] += int(frd.sum())
            rep['max_ratio_exact'] = max(rep['max_ratio_exact'], float(np.max(d64 / tol64)))
            rep['max_ratio_renderer'] = max(rep['max_ratio_renderer'], float(np.max(d32 / tol32)))
            rep['max_dist_exact_m'] = max(rep['max_dist_exact_m'], float(d64.max()))
            rep['max_dist_renderer_m'] = max(rep['max_dist_renderer_m'], float(d32.max()))
            for i in np.nonzero(fe | frd)[0][:8]:
                rep['worst'].append(dict(object=o.sid, triangle_local=int(tab_w.T_TRI[m[i]] - tri_off[k]),
                                         dist_exact_m=float(d64[i]), tol_exact_m=float(tol64[i]), dist_renderer_m=float(d32[i]),
                                         tol_renderer_m=float(tol32[i]), aspect=float(aspect[i])))
    return rep


# ------------------------------------------------------------------ identity
def identity(objs, tab, poses, poser):
    tab_w = C.transform_tables(tab, objs, poses)
    Rm = np.stack([poses[k][0] for k in tab.POBJ])
    dmax, bmax = G.posed_geometry_check(objs, tab_w, poser.params, poser)
    return {'N': int(tab_w.N), 'N_T0': int(tab.N), 'ids_equal': bool(np.array_equal(tab_w.POBJ, tab.POBJ)
                                                                       and np.array_equal(tab_w.PSIDE, tab.PSIDE)),
            'area_identical': bool(np.array_equal(tab_w.PAREA, tab.PAREA)),
            'frame_transport_err_max': float(np.max(np.abs(np.einsum('nij,nj->ni', Rm, tab.PN) - tab_w.PN))),
            'posed_plane_dist_max_m': dmax, 'posed_bary_excess_max': bmax}


# ------------------------------------------------------------------ rules / stability
def geom_set(tab, movers, prev, boxes):
    s_mov, r0m = IV.mover_masks(tab, K, movers, prev[0])
    return s_mov | r0m | IV._box_mask(prev[2], boxes)


def classify_unexplained(prev_hit, cur_hit, gid_prev, gid_cur, pairset, idx):
    out = {'hit_vs_miss': 0, 'same_primitive': 0, 'coincident_pair': 0, 'other': 0}
    for i in idx:
        a, b = int(prev_hit[i]) >= 0, int(cur_hit[i]) >= 0
        if a != b:
            out['hit_vs_miss'] += 1
        elif gid_prev[i] == gid_cur[i]:
            out['same_primitive'] += 1
        elif (min(gid_prev[i], gid_cur[i]), max(gid_prev[i], gid_cur[i])) in pairset:
            out['coincident_pair'] += 1
        else:
            out['other'] += 1
    return out


# ------------------------------------------------------------------ main
def run(outdir, case):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    T = {}
    tic = lambda: time.perf_counter()
    t0 = tic(); sc, objs = DI.load_objs(case); T['load'] = tic() - t0
    b1 = C.B1(objs)
    tab = b1.tab
    nobj = len(objs)
    poses0 = C.identity_poses(nobj)
    delta, Ldiag = CO.delta_for(CO.renderer_vertices(objs, poses0))
    rep = {'case': case, 'protocol': PROT['id'], 'mitsuba': mi.__version__, 'drjit': dr.__version__, 'N': int(tab.N),
           'records': int(tab.N * K), 'triangles': int(sum(len(o.F) for o in objs)), 'delta_m': delta, 'eps_x_m': delta,
           'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    Lrng = np.random.default_rng(int(CFG['operator_seed']))
    L = Lrng.random((tab.N, NB))
    # ---------------- addressing (case level, CPU + T0 GPU)
    t0 = tic(); di = DI.run(case); T['roundtrip'] = tic() - t0
    ex = DE.run(case, {case: di}) if di['disagree'] else {'artifact_pieces': 0, 'records_total': 0, 'records': []}
    rep['addressing'] = {'roundtrip': {'points': di['points'], 'disagree': di['disagree'], 'summary': di['summary']},
                         'exact_reclip': {'artifact_pieces': ex['artifact_pieces'], 'records_total': ex['records_total'],
                                          'same_object_and_class': int(sum(r['got_object'] == r['object']
                                                                           and r['got_key_class'] == r['triangle_class']
                                                                           for r in di['records'])),
                                          'unmatched_float_area_m2_max': max([x['triangle_unmatched_float_area_m2']
                                                                              for x in ex['records']], default=0.0),
                                          'piece_area_m2_max': max([x['float64_piece_area_m2'] for x in ex['records']],
                                                                   default=0.0)}}
    t0 = tic(); pairs0 = BQ.detect_full(objs, poses0, delta, log=Q.log); T['detect_T0'] = tic() - t0
    co0 = BQ.Coincidence(objs, poses0, pairs0, delta)
    rep['coincidence_T0'] = {'pairs': int(len(pairs0)), 'triangles': int(len(co0.tris)), 'MAXP': co0.MAXP, 'bytes': co0.nbytes()}
    rep['tables_hash'] = tab_hash(tab); rep['tables_pairs_hash'] = tab_hash(tab, pairs0)
    ctxH = X.Ctx129(sc, objs, b1, 'B1')
    ctxQ = BQ.CtxQ(sc, objs, b1, co0)
    g0 = P.MG.MeshGeom(P.MG.mesh_arrays(sc, mi))
    rep['addressing']['gpu_lookup_T0_H'] = SA.gpu_lookup_check(ctxH, b1, n=int(CFG['lookup_rays_T0']), seed=129010)
    rep['addressing']['gpu_lookup_T0_Q'] = q_lookup_check(ctxQ, b1, n=int(CFG['lookup_rays_T0']), seed=129010)
    # ---------------- T0 states
    t0 = tic(); H0 = ctxH.state_rays(); T['H_full_T0_first'] = tic() - t0
    H0b = ctxH.state_rays()
    t0 = tic(); Q0 = ctxQ.state_rays_q(ext=['gid']); T['Q_full_T0_first'] = tic() - t0
    t0 = tic(); Q0b = ctxQ.state_rays_q(); T['Q_full_T0'] = tic() - t0
    Q0 = (*Q0[:4], Q0[4]['gid'])
    rep['T0'] = {'H_repeat_equal': bool(all(np.array_equal(a, b) for a, b in zip(H0, H0b))),
                 'Q_repeat_equal': bool(all(np.array_equal(a, b) for a, b in zip(Q0[:4], Q0b))),
                 'Q_vs_H': compare(Q0, H0, L),
                 'Q_vs_H_classes': qh_classes(Q0, H0, tab),
                 'Q_flags': {'coincident': int(((Q0[3] & 1) > 0).sum()), 'canon_differs': int(((Q0[3] & 2) > 0).sum()),
                             'residual': int(((Q0[3] & 4) > 0).sum()), 'tie': int(((Q0[3] & 8) > 0).sum())},
                 'hash_H': rec_hash(H0), 'hash_Q': rec_hash(Q0, Q0[3]), 'identity': identity(objs, tab, poses0, ctxH.poser),
                 'correspondence': correspondence(objs, tab, poses0, ctxH.poser),
                 'correspondence_original_attrib': D2.step_report(objs, tab, poses0, [])}
    t0 = tic()
    rep['T0']['csa_reference'] = csa_reference(ctxQ, b1, objs, co0, np.nonzero((Q0[3] & 1) > 0)[0])
    T['csa_reference_T0'] = tic() - t0
    del H0b, Q0b
    Q.log(case, 'T0', json.dumps({k: rep['T0'][k] for k in ('H_repeat_equal', 'Q_repeat_equal', 'Q_flags')}))
    rep['edits'] = []
    tri_obj = np.searchsorted(co0.off, np.arange(co0.off[-1]), side='right') - 1
    for ed in edits_for(case):
        ids = G.resolve_movers(objs, ed['movers'])
        focus = np.isin(tri_obj, ids)
        stat = pairs0[~(focus[pairs0[:, 0]] | focus[pairs0[:, 1]])]
        er = {'id': ed['id'], 'movers': [objs[k].sid for k in ids], 'steps': []}
        poses = poses0
        prevH, prevQ = H0, Q0                     # full states at the previous pose
        chH, chQ = list(H0[:3]), list(Q0[:4])      # consecutive reconstruction chains
        co_prev = co0
        for si_, step in enumerate(ed['steps']):
            prev_poses = poses
            poses = G.compose(poses, ids, step, objs)
            sr = {'step': si_, 'op': step}
            Ts = {}
            # coincidence tables: incremental (static pairs + mover-focused detection) and full
            t0 = tic()
            dyn = CO.detect(CO.renderer_vertices(objs, poses), [o.F for o in objs], delta, focus=focus)['pairs']
            pinc = np.unique(np.concatenate([stat, dyn]), axis=0) if len(dyn) else stat
            Ts['detect_incremental'] = tic() - t0
            t0 = tic(); pfull = BQ.detect_full(objs, poses, delta); Ts['detect_full'] = tic() - t0
            co_inc = BQ.Coincidence(objs, poses, pinc, delta); co_full = BQ.Coincidence(objs, poses, pfull, delta)
            sr['coincidence'] = {'pairs_incremental': int(len(pinc)), 'pairs_full': int(len(pfull)),
                                 'incremental_equals_full': bool(np.array_equal(pinc, pfull)), 'MAXP': co_full.MAXP,
                                 'MAXC': co_full.MAXC}
            sr['pairs_hash'] = hashlib.sha256(np.ascontiguousarray(pfull).tobytes()).hexdigest()
            sr['pose_is_identity'] = is_identity(poses)
            sr['pose_max_dev_from_identity'] = float(max(max(np.max(np.abs(R - np.eye(3))), np.max(np.abs(t))) for R, t in poses))
            ctxH.set_poses(poses); ctxQ.set_poses(poses)
            # identity, correspondence, lookups, B0
            sr['identity'] = identity(objs, tab, poses, ctxH.poser)
            sr['correspondence'] = correspondence(objs, tab, poses, ctxH.poser)
            sr['correspondence_original_attrib'] = D2.step_report(objs, tab, poses, ids)
            sr['lookup_H'] = SA.gpu_lookup_check(ctxH, b1, n=int(CFG['lookup_rays_step']), seed=129020 + si_)
            ctxQ.set_coincidence(co_full)
            sr['lookup_Q'] = q_lookup_check(ctxQ, b1, n=int(CFG['lookup_rays_step']), seed=129020 + si_)
            sr['B0'] = G.b0_report(objs, sc, poses, g0)
            # full states
            t0 = tic(); Hs = ctxH.state_rays(); Ts['H_full'] = tic() - t0
            Hs2 = ctxH.state_rays()
            t0 = tic(); Qs = ctxQ.state_rays_q(ext=['gid']); Ts['Q_full'] = tic() - t0
            Qs2 = ctxQ.state_rays_q()
            Qs = (*Qs[:4], Qs[4]['gid'])
            sr['repeat'] = {'H': bool(all(np.array_equal(a, b) for a, b in zip(Hs, Hs2))),
                            'Q': bool(all(np.array_equal(a, b) for a, b in zip(Qs[:4], Qs2)))}
            del Hs2, Qs2
            sr['Q_flags'] = {'coincident': int(((Qs[3] & 1) > 0).sum()), 'canon_differs': int(((Qs[3] & 2) > 0).sum()),
                             'residual': int(((Qs[3] & 4) > 0).sum()), 'tie': int(((Qs[3] & 8) > 0).sum())}
            t0 = tic()
            sr['csa_reference'] = csa_reference(ctxQ, b1, objs, co_full, np.nonzero((Qs[3] & 1) > 0)[0])
            Ts['csa_reference'] = tic() - t0
            sr['hash_H'] = rec_hash(Hs); sr['hash_Q'] = rec_hash(Qs, Qs[3])
            box_prev = G.aabb(objs, ids, prev_poses, CFG['aabb_pad_m']); box_cur = G.aabb(objs, ids, poses, CFG['aabb_pad_m'])
            box_T0 = G.aabb(objs, ids, poses0, CFG['aabb_pad_m'])
            pairset = {(int(a), int(b)) for a, b in np.concatenate([co_prev.pairs, co_full.pairs, pairs0])}
            # WL129 frozen-rule reproduction (vs T0, H; Module G definition)
            sr['wl129_frozen_relation_H'] = G.relation_change(objs, tab, H0[0], H0[2], Hs[0], H0[1], Hs[1], Hs[2], ids,
                                                              [box_T0, box_cur], K)
            for arm, full, prevfull, T0s, chain in (('H', Hs, prevH, H0, chH), ('Q', Qs, prevQ, Q0, chQ)):
                a = {}
                fl_chain = chain[3] if arm == 'Q' else None
                fl_T0 = T0s[3] if arm == 'Q' else None
                # rules
                for mode, ref, boxes, fl in (('consecutive', chain, [box_prev, box_cur], fl_chain),
                                             ('T0', T0s, [box_T0, box_cur], fl_T0)):
                    inv_l, parts = IV.legit_rule(tab, K, ids, ref, boxes, fl)
                    acc, ch = IV.account(ref, full, inv_l)
                    inv_f = IV.frozen_rule(tab, K, ids, ref, full, boxes)
                    acc_f, _ = IV.account(ref, full, inv_f)
                    m = {'legit': acc, 'legit_parts': parts, 'frozen_reference': acc_f,
                         'selectivity_changed_over_invalidated': float(acc['covered'] / max(acc['invalidated'], 1))}
                    # reconstruction: recompute the legit-invalid records with the incremental coincidence tables
                    idx = np.nonzero(inv_l)[0]
                    t0 = tic()
                    if arm == 'Q':
                        ctxQ.set_coincidence(co_inc)
                        part = ctxQ.state_rays_q(idx)
                        ctxQ.set_coincidence(co_full)
                        rec = splice(ref, idx, part, 4)
                    else:
                        part = ctxH.state_rays(idx)
                        rec = splice(ref, idx, part, 3)
                    m['partial_s'] = tic() - t0
                    m['reconstruction_vs_full'] = compare(rec, full, L)
                    if arm == 'Q':
                        m['residual_full_not_invalidated'] = int((((full[3] & 4) > 0) & ~inv_l).sum())
                        m['reconstruction_residual_flag_equal'] = bool(np.array_equal(rec[3] & 4, full[3] & 4))
                    m['fallback_full_invalidation'] = False
                    a[mode] = m
                    if mode == 'consecutive':
                        new_chain = rec
                # label stability: changes of records outside the geometric dependency set, against the full previous state
                # and against T0
                for mode, ref, boxes in (('vs_prev_full', prevfull, [box_prev, box_cur]), ('vs_T0', T0s, [box_T0, box_cur])):
                    dep = geom_set(tab, ids, ref, boxes)
                    ch = IV.changed(canon(ref)[0], canon(ref)[1], canon(full)[0], canon(full)[1])
                    une = np.nonzero(ch & ~dep)[0]
                    s = {'changed': int(ch.sum()), 'unexplained': int(len(une)), 'dependency_set': int(dep.sum())}
                    if len(une):
                        s['class'] = classify_unexplained(ref[0], full[0], (prevQ if mode == 'vs_prev_full' else Q0)[4],
                                                          Qs[4], pairset, une)
                        s['same_endpoint'] = int(np.sum(np.all(ref[2][une] == full[2][une], 1)))
                        s['endpoint_maxabs'] = float(np.max(np.abs(ref[2][une].astype(np.float64) - full[2][une])))
                    if arm == 'Q':
                        s['residual_outside_dependency_full'] = int((((full[3] & 4) > 0) & ~dep).sum())
                    a['stability_' + mode] = s
                if is_identity(poses):
                    a['return_to_T0'] = compare(full, T0s, L)
                    if arm == 'Q':
                        a['return_to_T0']['residual_flag_equal'] = bool(np.array_equal(full[3] & 4, T0s[3] & 4))
                        a['return_to_T0']['record_exact'] = a['return_to_T0']['record_exact'] and a['return_to_T0']['residual_flag_equal']
                elif si_ == len(ed['steps']) - 1:
                    # the edit ends near (not bitwise at) identity: descriptive comparison with T0, not a return-to-T0 test
                    a['end_vs_T0_descriptive'] = compare(full, T0s, L)
                sr[arm] = a
                if arm == 'H':
                    chH = new_chain
                else:
                    chQ = new_chain
            sr['timing_s'] = Ts
            Q.log(case, ed['id'], si_, json.dumps({arm: {md: (sr[arm][md]['legit']['coverage'],
                                                               sr[arm][md]['reconstruction_vs_full']['record_exact'],
                                                               sr[arm][md]['legit']['invalidated_frac'])
                                                          for md in ('consecutive', 'T0')} for arm in ('H', 'Q')}),
                  json.dumps({arm: sr[arm]['stability_vs_prev_full']['unexplained'] for arm in ('H', 'Q')}))
            er['steps'].append(sr)
            prevH, prevQ, co_prev = Hs, Qs, co_full
            Q.save_json(outdir / f'eval_{case}.json', {**rep, 'edits': rep['edits'] + [er], 'timing_s': T})
        rep['edits'].append(er)
        ctxH.set_poses(poses0); ctxQ.set_poses(poses0); ctxQ.set_coincidence(co0)
    # ---------------- final T0 (rebuilt acceleration structure after every edit)
    Hf = ctxH.state_rays(); Qf = ctxQ.state_rays_q()
    rep['final_T0'] = {'H_equal_T0': compare(Hf, H0, L)['record_exact'],
                       'Q_equal_T0': bool(compare(Qf, Q0, L)['record_exact'] and np.array_equal(Qf[3] & 4, Q0[3] & 4)),
                       'Q_all_flag_bits_equal_T0': bool(np.array_equal(Qf[3], Q0[3])),
                       'hash_H': rec_hash(Hf), 'hash_Q': rec_hash(Qf, Qf[3])}
    rep['timing_s'] = T
    rep['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    Q.save_json(outdir / f'eval_{case}.json', rep)
    (outdir / f'eval_{case}.json.done').write_text('done')
    return rep


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
