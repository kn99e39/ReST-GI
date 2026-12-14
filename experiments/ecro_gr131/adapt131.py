"""WL131 carrier adapters (no frozen file modified).

WL86 world grid (WL126 / WL126D fixtures: pt86.Ctx, tracer115.Ctx115):
  proxies86(G, G_canon)        patch proxies from the analytic patch tables (rectangles exact; sphere patches from a 9 x 9 grid
                               of the patch_point map with a 1 % radius margin)
  trace86(ctx, pid, b, u0..u3, patches, cfg, sss, draws, seed)
                               couple126.trace_bank statements for GIVEN per-ray offsets (front test, patch_bin, sender query,
                               physical126.response at cohort hits) + hit / distance of every valid ray (any patch)
B1-Q (WL129A CtxQ on mesh102 B1 tables):
  proxiesB1(ctx, tab_canon)    patch proxies from the posed piece triangles (exact AABB / support), normal cone of the oriented
                               piece-triangle normals
  relation_q(ctxQ, pid, b, u0..u3)
                               CtxQ.state_rays_q statements with GIVEN per-ray offsets (the generalisation the WL129A code lacks);
                               with the native offsets it must reproduce state_rays_q record-for-record (test in dev131)
"""
import math

import numpy as np

import gr131 as G

R_PAD = 2e-4          # ray origins sit 1e-4 off the surface along the patch normal: receiver / sender spheres padded by 2e-4 m


# --------------------------------------------------------------------------------------------------------- WL86 proxies
def proxies86(Gm, G_canon=None):
    N = Gm.N
    sph = Gm.PSID == G_SID_SPHERE(Gm)
    lo = np.zeros((N, 3)); hi = np.zeros((N, 3)); c = np.zeros((N, 3)); r = np.zeros(N)
    a = np.zeros((N, 3)); beta = np.zeros(N); rmin = np.zeros(N)
    nrm = Gm.PN / np.linalg.norm(Gm.PN, axis=1, keepdims=True)
    for p in range(N):
        if not sph[p]:
            P = np.stack([Gm.PO[p], Gm.PO[p] + Gm.PE1[p], Gm.PO[p] + Gm.PE2[p], Gm.PO[p] + Gm.PE1[p] + Gm.PE2[p]])
            margin = 0.0
            nn = nrm[p][None]
        else:
            ip, iz = Gm.PSPH[p]
            nzs, nps = _sph_grid(Gm)
            s = np.linspace(0, 1, 9)
            A, B = np.meshgrid(s, s)
            z = (iz + B.ravel()) * (2.0 / nzs) - 1.0
            ph = (ip + A.ravel()) * (2 * math.pi / nps) - math.pi
            rr = np.sqrt(np.maximum(1 - z * z, 0))
            nn = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1)
            P = Gm.SC + Gm.SR * nn
            margin = 0.01 * Gm.SR
        lo[p] = P.min(0) - margin; hi[p] = P.max(0) + margin
        c[p] = 0.5 * (lo[p] + hi[p])
        r[p] = np.linalg.norm(P - c[p], axis=1).max() + margin + R_PAD
        if len(nn) == 1:
            a[p], beta[p] = nn[0], 0.0
        else:
            ax = nn.mean(0); ax /= np.linalg.norm(ax)
            a[p] = ax; beta[p] = float(np.arccos(np.clip(nn @ ax, -1, 1)).max()) + math.radians(5.0)
        rmin[p] = float((P @ nrm[p]).min()) - margin
    return G.Proxies(Gm.PSID, lo, hi, c, r, a, beta, Gm.PAREA.copy(), Gm.PT.copy(), Gm.PB.copy(), nrm, rmin)


def G_SID_SPHERE(Gm):
    import scene86 as S86
    return S86.SID_SPHERE


def _sph_grid(Gm):
    import scene86 as S86
    return S86.SPH_NZ, S86.SPH_NPHI


# --------------------------------------------------------------------------------------------------------- WL86 tracing
def trace86(ctx, pid, b, u0, u1, u2, u3, patches, cfg, sss, draws, seed, response=True, lanes=1 << 16):
    """couple126.trace_bank statements with given rays. Returns dict(q [n,4] (u, v, z, phi01), bn, src, sq, sb, ref [2,n,3],
    hit [n] (any patch, -1 invalid / miss), t [n])."""
    import physical126 as P6
    from source125b import F, U, dr, mi
    n = len(pid)
    z = (b // G.NPHI + u2.astype(np.float64)) / G.NZ
    f = (b % G.NPHI + u3.astype(np.float64)) / G.NPHI
    q = np.stack([u0, u1, z, f], 1).astype(np.float32)
    src = np.full(n, -1, np.int32); coord = np.zeros((n, 4), np.float32); sbin = np.zeros(n, np.int64)
    ref = np.zeros((2, n, 3), np.float32); hit_all = np.full(n, -1, np.int32); t_all = np.full(n, np.inf, np.float32)
    for start in range(0, n, lanes):
        sec = slice(start, start + lanes)
        p = U(np.ascontiguousarray(pid[sec], dtype=np.uint32))
        uu, vv, zz, ff = (F(np.ascontiguousarray(x, dtype=np.float32)) for x in q[sec].T)
        t, bv, nz = ctx.patch_frame(p)
        point, nn, _ = ctx.patch_point(p, uu, vv)
        az = (2 * ff - 1) * math.pi
        h = dr.sqrt(dr.maximum(1 - zz * zz, 0.))
        w = t * (h * dr.cos(az)) + bv * (h * dr.sin(az)) + nz * zz
        ok = dr.dot(w, nn) > 1e-3
        ray = mi.Ray3f(point + 1e-4 * nn, w)
        si = ctx.scene.ray_intersect(ray, ok)
        valid = ok & si.is_valid() & (si.to_local(-w).z > 1e-6)
        sid = ctx.shape_id(si)
        hitp, bins = ctx.patch_bin(si, sid, -w)
        hh, bb, vv_ = P6.as_columns(hitp, bins, valid).T.astype(np.int32)
        tt = np.asarray(dr.select(valid, si.t, np.inf), np.float32)
        hit_all[sec] = np.where(vv_.astype(bool), hh, -1)
        t_all[sec] = tt
        ix = np.flatnonzero(vv_.astype(bool) & np.isin(hh, patches))
        if not len(ix):
            continue
        idx = U(ix.astype(np.uint32))
        gsi = dr.gather(mi.SurfaceInteraction3f, si, idx)
        gw = -dr.gather(mi.Vector3f, w, idx)
        gh = dr.gather(U, hitp, idx)
        ta, bi, no = ctx.patch_frame(gh)
        a0, a1 = ctx.subcoord(gsi, gh)
        query = P6.as_columns(a0, a1, dr.dot(gw, no), (dr.atan2(dr.dot(gw, bi), dr.dot(gw, ta)) + math.pi) / (2 * math.pi))
        query[:, :2] = query[:, :2].clip(0, 1)
        src[start + ix] = hh[ix]; coord[start + ix] = query; sbin[start + ix] = bb[ix]
        if response:
            out, viol = P6.response(ctx, ray, si, sid, ix, cfg, sss, draws, seed + start * 11)
            assert not np.any(viol), viol
            ref[:, start + ix] = out
    return dict(q=q, bn=b.astype(np.int64), src=src, sq=coord, sb=sbin, ref=ref, hit=hit_all, t=t_all)


# --------------------------------------------------------------------------------------------------------- R-Control
def control_offsets(kind, n, seed, kappa=8):
    """Verbatim copy of WL129 eval129.control_offsets (so WL86 processes need not import the B1 stack); equality with the
    original is asserted in the B1 process (dev131 / chain)."""
    NB = G.NB
    rng = np.random.default_rng(seed)
    K = NB * kappa
    u = rng.random((4, n, K), np.float32)
    if kind == 'iid':
        return u
    gx, gy = 2, kappa // 2
    cell = np.arange(kappa)
    cx, cy = (cell % gx).astype(np.float32), (cell // gx).astype(np.float32)

    def strat(a, b, perm=None):
        a = a.reshape(n, NB, kappa); b = b.reshape(n, NB, kappa)
        ix, iy = (cx, cy) if perm is None else (cx[perm], cy[perm])
        return (((ix + a) / gx).reshape(n, K), ((iy + b) / gy).reshape(n, K))
    out = u.copy()
    if kind in ('S', 'SA'):
        perm = np.argsort(rng.random((n, NB, kappa)), -1) if kind == 'SA' else None
        out[0], out[1] = strat(u[0], u[1], perm)
    if kind in ('A', 'SA'):
        out[2], out[3] = strat(u[2], u[3])
    return np.clip(out, 0.0, np.float32(0.99999994))


# --------------------------------------------------------------------------------------------------------- B1 proxies
def proxiesB1(ctx, tab_canon):
    """Posed proxies of a Ctx129 / CtxQ (world tables at the current poses)."""
    import carrier129 as C
    w = C.transform_tables(tab_canon, ctx.objs, ctx.poser.poses)
    N = w.N
    V0 = w.T_V0; V1 = V0 + w.T_E1; V2 = V0 + w.T_E2
    tp = np.asarray(w.T_PID, np.int64)
    order = np.argsort(tp, kind="stable")
    assert np.all(np.diff(tp) >= 0), "piece triangles are stored grouped by patch"
    starts = np.r_[0, np.flatnonzero(np.diff(tp)) + 1]
    owners = tp[starts]
    assert np.array_equal(owners, np.arange(N)), "every patch owns >= 1 piece triangle"
    vmin = np.minimum(np.minimum(V0, V1), V2); vmax = np.maximum(np.maximum(V0, V1), V2)
    lo = np.minimum.reduceat(vmin, starts, axis=0); hi = np.maximum.reduceat(vmax, starts, axis=0)
    c = 0.5 * (lo + hi)
    PN = w.PN / np.linalg.norm(w.PN, axis=1, keepdims=True)
    d = np.max(np.stack([np.linalg.norm(V - c[tp], axis=1) for V in (V0, V1, V2)]), 0)
    r = np.maximum.reduceat(d, starts) + R_PAD
    tn = np.cross(w.T_E1, w.T_E2)
    tl = np.linalg.norm(tn, axis=1)
    tn = tn / np.maximum(tl, 1e-300)[:, None]
    sgn = np.sign((tn * PN[tp]).sum(1))
    tn = tn * np.where(sgn == 0, 1.0, sgn)[:, None]
    ang = np.arccos(np.clip((tn * PN[tp]).sum(1), -1, 1))
    ang = np.where(tl > 0, ang, 0.0)
    beta = np.maximum.reduceat(ang, starts) + 1e-6
    sup = np.min(np.stack([(V * PN[tp]).sum(1) for V in (V0, V1, V2)]), 0)
    rmin = np.minimum.reduceat(sup, starts)
    return G.Proxies(w.POBJ, lo, hi, c, r, PN, beta, np.asarray(w.PAREA, np.float64), w.PT / np.linalg.norm(w.PT, axis=1, keepdims=True),
                     w.PB / np.linalg.norm(w.PB, axis=1, keepdims=True), PN, rmin)


# --------------------------------------------------------------------------------------------------------- B1-Q relation
def relation_q(ctx, pid, b, u0, u1, u2, u3, chunk=1 << 22, seg=False, hist=False):
    """CtxQ.state_rays_q receiver statements for given rays. Returns hit int32 (-1), hbin uint8, z float64 (receiver cosine),
    t float32 (distance; 30 on a miss as the historical segment), flags uint8; with seg=True also the WL129A segment
    float32 [n, 6] (origin o, end e = o + w t, as CtxQ.state_rays_q stores it) as a 6th value; with hist=True a final dict
    with the historical B1 address of the same rays (hist_hit, hist_bin, front, front_c, sid, sid_c) for the CSA audit."""
    from b1q129a import CtxQ  # noqa: F401
    mi, dr = ctx_mi_dr()
    F, U, I32, F64 = mi.Float, mi.UInt32, mi.Int32, mi.Float64
    n = len(pid)
    keys = ("hit", "bin", "t", "flags") + (("ox", "oy", "oz", "ex", "ey", "ez") if seg else ()) \
        + (("hist_hit", "hist_bin", "front", "front_c", "sid", "sid_c") if hist else ())
    out = {k: [] for k in keys}
    for c0 in range(0, n, chunk):
        sl = slice(c0, c0 + chunk)
        pp = U(np.ascontiguousarray(pid[sl].astype(np.uint32)))
        bb = U(np.ascontiguousarray(b[sl].astype(np.uint32)))
        g = lambda a: F(np.ascontiguousarray(a[sl], dtype=np.float32))
        p, nn, (t, bv, nz) = ctx.patch_point(pp, g(u0), g(u1))
        wl = ctx.dir_in_bin(bb, g(u2), g(u3))
        w = t * wl.x + bv * wl.y + nz * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        vals = _csa_receiver(ctx, o, w, ok, hist=hist)
        if seg:
            e = o + w * vals["t"]
            vals.update(ox=o.x, oy=o.y, oz=o.z, ex=e.x, ey=e.y, ez=e.z)
        dr.eval(*vals.values()); dr.sync_thread()
        for k in out:
            out[k].append(np.asarray(vals[k]).copy())
    o_ = {k: np.concatenate(v) for k, v in out.items()}
    z = (b // G.NPHI + u2.astype(np.float32).astype(np.float64)) / G.NZ
    res = (o_["hit"].astype(np.int32), o_["bin"].astype(np.uint8), z, o_["t"].astype(np.float32), o_["flags"].astype(np.uint8))
    if seg:
        res = res + (np.stack([o_[k] for k in ("ox", "oy", "oz", "ex", "ey", "ez")], 1).astype(np.float32),)
    if hist:
        res = res + ({k: o_[k] for k in ("hist_hit", "hist_bin", "front", "front_c", "sid", "sid_c")},)
    return res


def ctx_mi_dr():
    import mitsuba as mi
    import drjit as dr
    return mi, dr


def _csa_receiver(self, o, w, ok, hist=False):
    """Verbatim receiver part of b1q129a.CtxQ.state_rays_q (historical address, CSA canonical address on a tie / residual)."""
    mi, dr = ctx_mi_dr()
    F, U, I32, F64 = mi.Float, mi.UInt32, mi.Int32, mi.Float64
    si = self.scene.ray_intersect(mi.Ray3f(o, w), ok)
    sid = self.shape_id(si)
    valid = ok & si.is_valid()
    ph, front = self.patch_of(si, sid, -w)
    tt = dr.select(valid, si.t, 30.0)
    gid = dr.gather(U, self.FOFF, sid, valid) + si.prim_index
    ci = dr.gather(I32, self.CIDX, gid, valid)
    co = valid & (ci >= 0)
    o64 = (F64(o.x), F64(o.y), F64(o.z)); w64 = (F64(w.x), F64(w.y), F64(w.z))
    d_r, _, _ = self._test(self._tri(ci, co), o64, w64)
    pass_r = co & (d_r <= self.co.eps_x)
    BIG = U(0xFFFFFFFF)
    npass = I32(0)
    bestk = BIG; bestg = BIG; bestc = I32(-1); bestt = F64(0.0)
    bnx, bny, bnz = F64(0.0), F64(0.0), F64(0.0)
    comp = dr.gather(I32, self.CCOMP, ci, co)
    off = dr.gather(I32, self.CCOFF, comp, co); cnt = dr.gather(I32, self.CCCNT, comp, co)
    for j in range(self.co.MAXC):
        act = co & (I32(j) < cnt)
        pc = dr.gather(I32, self.CCMEM, off + j, act)
        d_c, t_c, n_c = self._test(self._tri(pc, act), o64, w64)
        pass_c = act & (d_c <= self.co.eps_x)
        npass += dr.select(pass_c, I32(1), I32(0))
        g_c = dr.gather(U, self.CGID, U(dr.maximum(pc, 0)), act)
        facing = (n_c[0] * w64[0] + n_c[1] * w64[1] + n_c[2] * w64[2]) < 0
        k_c = g_c + dr.select(facing, U(0), U(0x80000000))
        take = pass_c & (k_c < bestk)
        bestk = dr.select(take, k_c, bestk); bestg = dr.select(take, g_c, bestg); bestc = dr.select(take, pc, bestc)
        bestt = dr.select(take, t_c, bestt)
        bnx = dr.select(take, n_c[0], bnx); bny = dr.select(take, n_c[1], bny); bnz = dr.select(take, n_c[2], bnz)
    resid = co & ~pass_r
    have = co & (bestc >= 0) & ((npass >= 2) | resid)
    sid_c = dr.gather(U, self.CTOBJ, U(dr.maximum(bestc, 0)), have)
    tri_c = dr.select(have, bestg, gid)
    tc32 = F(bestt)
    pc_w = o + w * tc32
    x_c = self.to_object(sid_c, pc_w)
    front_c = (F(bnx) * (-w.x) + F(bny) * (-w.y) + F(bnz) * (-w.z)) > 0
    ph_c = self._lookup(sid_c, tri_c, x_c, front_c, have)
    ph_q = dr.select(have, ph_c, ph)
    pu = U(dr.maximum(ph_q, 0))
    tt_, bv_, nn_ = self.patch_frame(pu)
    bh = self.bin_of(dr.dot(-w, tt_), dr.dot(-w, bv_), dr.dot(-w, nn_))
    hit = dr.select(valid & (ph_q >= 0), ph_q, I32(-1))
    tq = dr.select(have, tc32, tt)
    flags = dr.select(co, U(1), U(0)) | dr.select(have & (bestg != gid), U(2), U(0)) | dr.select(resid, U(4), U(0)) \
        | dr.select(co & (npass >= 2), U(8), U(0))
    out = dict(hit=hit, bin=bh, t=tq, flags=flags)
    if hist:                      # historical B1 address (statements of Ctx129 kind B1: patch_of on the reported hit)
        ph0 = U(dr.maximum(ph, 0))
        t0_, b0_, n0_ = self.patch_frame(ph0)
        out.update(hist_hit=dr.select(valid & (ph >= 0), ph, I32(-1)),
                   hist_bin=self.bin_of(dr.dot(-w, t0_), dr.dot(-w, b0_), dr.dot(-w, n0_)),
                   front=dr.select(front, U(1), U(0)), front_c=dr.select(have & front_c, U(1), U(0)),
                   sid=dr.select(valid, sid, U(0xFFFFFFFF)), sid_c=dr.select(have, sid_c, U(0xFFFFFFFF)))
    return out
