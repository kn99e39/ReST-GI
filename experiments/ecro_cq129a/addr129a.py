"""WL129A relation-record addressing probes (GPU): the WL129 relation statement (pt114a.Ctx.state_rays) with every intermediate
quantity exposed, for any subset of records. B1-Historical semantics are unchanged: same sender points, offsets, directions,
ray, patch lookup and bin statements.
"""
import numpy as np

import cq129a as Q  # noqa: F401
import ctx129 as X

P, mi, dr = X.P, X.mi, X.dr
F, U, I32 = P.F, P.U, P.I32
K, KAPPA = P.K, P.KAPPA


def state_rays_ext(ctx, idx=None, chunk=1 << 22):
    """Extended relation records. Returns dict of numpy arrays (same order as idx / all records)."""
    n_all = ctx.N * K
    idx = np.arange(n_all, dtype=np.int64) if idx is None else np.asarray(idx, np.int64)
    out = {}
    for c0 in range(0, len(idx), chunk):
        ii = idx[c0:c0 + chunk]
        ri = U(np.ascontiguousarray(ii.astype(np.uint32)))
        pid = ri // K; k = ri % K
        ug = lambda j: dr.gather(F, ctx.US[j], ri)
        p, nn, (t, bv, n) = ctx.patch_point(pid, ug(0), ug(1))
        wl = ctx.dir_in_bin(k // KAPPA, ug(2), ug(3))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
        sid = ctx.shape_id(si)
        ph, front = ctx.patch_of(si, sid, -w)
        pu = U(dr.maximum(ph, 0))
        tt_, bv_, nn_ = ctx.patch_frame(pu)
        bh = ctx.bin_of(dr.dot(-w, tt_), dr.dot(-w, bv_), dr.dot(-w, nn_))
        valid = ok & si.is_valid()
        hit = dr.select(valid & (ph >= 0), ph, I32(-1))
        tt = dr.select(valid, si.t, 30.0)
        e = o + w * tt
        xo = ctx.to_object(sid, si.p) if ctx.kind != 'B0' else si.p
        vals = dict(hit=hit, bin=bh, ok=ok, valid=si.is_valid(), pid_raw=ph, front=front, sid=sid, prim=si.prim_index, t=si.t,
                    ox=o.x, oy=o.y, oz=o.z, wx=w.x, wy=w.y, wz=w.z, ex=e.x, ey=e.y, ez=e.z, px=si.p.x, py=si.p.y, pz=si.p.z,
                    nx=si.n.x, ny=si.n.y, nz=si.n.z, sx=si.sh_frame.n.x, sy=si.sh_frame.n.y, sz=si.sh_frame.n.z,
                    xox=xo.x, xoy=xo.y, xoz=xo.z, u=si.uv.x, v=si.uv.y, sender_nx=nn.x, sender_ny=nn.y, sender_nz=nn.z)
        dr.eval(*vals.values()); dr.sync_thread()
        for kk, vv in vals.items():
            a = np.asarray(vv)
            out.setdefault(kk, []).append(a.copy())
    return {k: np.concatenate(v) for k, v in out.items()}


def basic(ext):
    """The three WL129 record arrays (hit int16, bin uint8, seg float32) from an extended record set."""
    hit = ext['hit'].astype(np.int16); bh = ext['bin'].astype(np.uint8)
    seg = np.stack([ext[k] for k in ('ox', 'oy', 'oz', 'ex', 'ey', 'ez')], 1).astype(np.float32)
    return hit, bh, seg


def tri_hit_t(o, d, A, B, Cc):
    """Float64 Moller-Trumbore distance of rays (o, d) to triangles (A, B, C); nan if no hit (barycentrics outside [0, 1])."""
    e1, e2 = B - A, Cc - A
    pv = np.cross(d, e2); det = (e1 * pv).sum(1)
    inv = 1.0 / np.where(det == 0, np.nan, det)
    tv = o - A
    u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1)
    v = (d * qv).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    return t, u, v
