"""WL129A B1-Q: the WL129 B1 persistent carrier with coincident-surface canonical receiver addressing (CSA).

What is identical to B1-Historical (bitwise): the patch tables (support, ids, areas, frames, sampling pieces), the piece-to-patch
lookup (object, face class, 25 cm cell, side), the relation sample points, offsets, directions, the 512 rays per patch, the 64 bins,
the 1e-4 m ray offset, the 1e-3 grazing cut, the bin statement, and every record whose hit primitive has no coincident partner.

What changes (CSA): if the primitive the tracer reports has coincident partners (coincide129a: same physical surface region within
DELTA), the receiver address may be computed from a canonical primitive instead of the reported one:
  component   the connected component of the reported primitive in the coincidence partner graph (partnership is not transitive;
              the component makes the candidate set independent of which member the tracer reports)
  candidates  the members of the component whose triangle contains the ray's intersection with its plane up to the edge-line
              distance EPS_X (float64 test against the renderer's posed float32 vertices)
  canonical   the candidate with the smallest key; key = global triangle id, + 2^31 if the candidate's geometric normal does not
              face the ray (a ray meets the side of a surface that faces it: back-to-back coincident triangles keep the facing one)
  tie         two or more candidates; only then is the canonical address used. A reported primitive that is the only candidate
              keeps the historical address and end point bit for bit.
  address     B1 lookup (object, face class, cell, side) of the canonical primitive at the point o + w t_c (t_c: the float64
              plane distance of the canonical primitive), side from the canonical primitive's geometric normal; bin from the canonical
              patch frame as before; the record end point is o + w t_c
The canonical choice depends only on the ray and the posed geometry, not on which tied primitive the acceleration structure reports,
which is the dependence that made WL129's receiver labels change under unrelated geometry updates.
  residual    a record whose reported primitive fails its own candidate test (the tracer reported a primitive the float64 test does
              not place under the ray within EPS_X): its canonical choice is not guaranteed to be independent of the report. Such
              records are flagged; the B1-Q invalidation rule treats them as invalid at every update (conservative ambiguity handling).
"""
import numpy as np

import coincide129a as CO
import cq129a as Q  # noqa: F401
import carrier129 as C
import ctx129 as X

P, mi, dr = X.P, X.mi, X.dr
F, U, I32, F64 = P.F, P.U, P.I32, P.F64
K, KAPPA = P.K, P.KAPPA


class Coincidence:
    """Partner tables at one pose. pairs: global triangle id pairs (a < b)."""

    def __init__(self, objs, poses, pairs, delta):
        self.delta = float(delta)
        self.eps_x = float(delta)
        self.poses = [(np.array(R), np.array(t)) for R, t in poses]
        Vs = CO.renderer_vertices(objs, poses)
        off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])])
        self.off = off
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        self.pairs = pairs
        tris = np.unique(pairs.ravel())
        self.tris = tris
        ntri = int(off[-1])
        cidx = np.full(ntri, -1, np.int64); cidx[tris] = np.arange(len(tris))
        self.CIDX_np = cidx
        tri_obj = np.searchsorted(off, tris, side='right') - 1
        V = np.zeros((len(tris), 3, 3))
        for k in np.unique(tri_obj):
            m = tri_obj == k
            V[m] = Vs[k][objs[k].F[tris[m] - off[k]]]
        self.V = V
        self.tri_obj = tri_obj
        # symmetric CSR partner lists in compact indices
        a = cidx[pairs[:, 0]]; b = cidx[pairs[:, 1]]
        src = np.concatenate([a, b]); dst = np.concatenate([b, a])
        order = np.lexsort((dst, src)); src, dst = src[order], dst[order]
        cnt = np.bincount(src, minlength=len(tris))
        self.POFF_np = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        self.PCNT_np = cnt.astype(np.int64)
        self.PID_np = dst.astype(np.int64)
        self.MAXP = int(cnt.max()) if len(cnt) else 0
        # connected components of the partner graph (compact indices): the candidate set of a reported primitive is its whole
        # component, so the candidate set does not depend on which member the tracer reports (partnership is not transitive)
        par = np.arange(len(tris))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for x, y in zip(a, b):
            rx, ry = find(x), find(y)
            if rx != ry:
                par[max(rx, ry)] = min(rx, ry)
        lab = np.array([find(x) for x in range(len(tris))], np.int64)
        _, comp = np.unique(lab, return_inverse=True)
        comp = np.asarray(comp).reshape(-1)
        order = np.argsort(comp, kind='stable')
        ccnt = np.bincount(comp, minlength=int(comp.max()) + 1 if len(comp) else 0)
        self.COMP_np = comp.astype(np.int64)
        self.COFF_np = np.concatenate([[0], np.cumsum(ccnt)[:-1]]).astype(np.int64)
        self.CCNT_np = ccnt.astype(np.int64)
        self.CMEM_np = order.astype(np.int64)                 # compact members grouped by component
        self.MAXC = int(ccnt.max()) if len(ccnt) else 0

    def nbytes(self):
        return int(4 * (len(self.CIDX_np) + len(self.COMP_np) + len(self.COFF_np) + len(self.CCNT_np) + len(self.CMEM_np)
                        + 2 * len(self.tris)) + self.V.nbytes)


def detect_full(objs, poses, delta, log=None):
    Vs = CO.renderer_vertices(objs, poses)
    r = CO.detect(Vs, [o.F for o in objs], delta, log=log)
    return r['pairs']


class CtxQ(X.Ctx129):
    """B1-Q relation context (kind 'B1' tables and lookup; CSA receiver addressing)."""

    def __init__(self, scene, objs, carrier, coinc):
        super().__init__(scene, objs, carrier, 'B1')
        self.set_coincidence(coinc)

    def set_coincidence(self, co):
        self.co = co
        self.CIDX = I32(co.CIDX_np.astype(np.int32))
        self.CV = F64(np.ascontiguousarray(co.V.reshape(-1)))
        z = lambda a, T, dt: T(a.astype(dt)) if len(a) else T(np.zeros(1, dt))
        self.CCOMP = z(co.COMP_np, I32, np.int32); self.CCOFF = z(co.COFF_np, I32, np.int32)
        self.CCCNT = z(co.CCNT_np, I32, np.int32); self.CCMEM = z(co.CMEM_np, I32, np.int32)
        self.CGID = z(co.tris, U, np.uint32); self.CTOBJ = z(co.tri_obj, U, np.uint32)
        if not len(co.tris):
            self.CV = F64(np.zeros(9))
        dr.eval(self.CIDX, self.CV, self.CCOMP, self.CCOFF, self.CCCNT, self.CCMEM, self.CGID, self.CTOBJ)

    # -------------------------------------------------------------- float64 candidate test
    def _tri(self, ci, act):
        g = lambda k: dr.gather(F64, self.CV, U(dr.maximum(ci, 0)) * 9 + k, act)
        return [g(k) for k in range(9)]

    @staticmethod
    def _test(v, o, w):
        """Edge-line distance of the ray's plane intersection to the triangle (0 inside) and the plane distance t (float64)."""
        ax, ay, az, bx, by, bz, cx, cy, cz = v
        e1 = (bx - ax, by - ay, bz - az); e2 = (cx - ax, cy - ay, cz - az)
        nx = e1[1] * e2[2] - e1[2] * e2[1]; ny = e1[2] * e2[0] - e1[0] * e2[2]; nz = e1[0] * e2[1] - e1[1] * e2[0]
        nl = dr.sqrt(nx * nx + ny * ny + nz * nz)
        inv_nl = dr.select(nl > 0, 1.0 / nl, 0.0)
        nx, ny, nz = nx * inv_nl, ny * inv_nl, nz * inv_nl
        den = nx * w[0] + ny * w[1] + nz * w[2]
        t = (nx * (ax - o[0]) + ny * (ay - o[1]) + nz * (az - o[2])) / dr.select(dr.abs(den) > 1e-12, den, 1.0)
        qx, qy, qz = o[0] + w[0] * t, o[1] + w[1] * t, o[2] + w[2] * t
        dmin = None
        for (px, py, pz), (rx, ry, rz) in (((ax, ay, az), (bx, by, bz)), ((bx, by, bz), (cx, cy, cz)), ((cx, cy, cz), (ax, ay, az))):
            ex, ey, ez = rx - px, ry - py, rz - pz
            el = dr.sqrt(ex * ex + ey * ey + ez * ez)
            # signed distance of q to the edge line inside the plane: ((e x (q - p)) . n) / |e|
            hx, hy, hz = qx - px, qy - py, qz - pz
            cxp = ey * hz - ez * hy; cyp = ez * hx - ex * hz; czp = ex * hy - ey * hx
            sd = (cxp * nx + cyp * ny + czp * nz) / dr.select(el > 0, el, 1.0)
            dmin = sd if dmin is None else dr.minimum(dmin, sd)
        dist = dr.maximum(-dmin, 0.0)
        ok = (nl > 0) & (dr.abs(den) > 1e-12)
        return dr.select(ok, dist, 1e30), t, (nx, ny, nz)

    # -------------------------------------------------------------- explicit B1 lookup
    def _lookup(self, sid, tri, x, front, act):
        cls = dr.gather(U, self.FCLS, tri, act)
        c0 = [I32(dr.floor(x[a] * (1.0 / self.CELL))) - self.CMIN[a] for a in range(3)]
        ax = cls // 2
        found = mi.Bool(False); idx = U(0)
        for dz in (0, -1, 1):
            c = [c0[a] + dr.select(ax == a, I32(dz), I32(0)) for a in range(3)]
            inside = (c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0) & (c[0] < self.CDIM[0]) & (c[1] < self.CDIM[1]) & (c[2] < self.CDIM[2])
            code = ((sid * 6 + cls) * self.CDIM[0] + U(dr.maximum(c[0], 0))) * (self.CDIM[1] * self.CDIM[2]) \
                + U(dr.maximum(c[1], 0)) * self.CDIM[2] + U(dr.maximum(c[2], 0))
            i_ = dr.binary_search(0, self.NKEYS - 1, lambda i: dr.gather(U, self.KEYS, i) < code)
            hit_ = act & inside & (dr.gather(U, self.KEYS, i_) == code) & ~found
            idx = dr.select(hit_, i_, idx); found |= hit_
        pid = dr.select(front, dr.gather(I32, self.KFRONT, idx, found), dr.gather(I32, self.KBACK, idx, found))
        return dr.select(found, pid, I32(-1))

    # -------------------------------------------------------------- relation
    def state_rays_q(self, idx=None, chunk=1 << 22, ext=False):
        """B1-Q relation records: hit int16, bin uint8, seg float32 [n,6], flags uint8 (bit0 the reported primitive has coincident
        partners, bit1 the canonical primitive differs from the reported one, bit2 residual, bit3 tie: two or more candidates).
        ext: False, True (every intermediate field) or a list of field names; with ext the extended fields are returned as a 5th
        element (dict)."""
        keep = None if ext is True else (set(ext) if ext else set())
        base = ('hit', 'bin', 'ox', 'oy', 'oz', 'ex', 'ey', 'ez', 'flags')
        n_all = self.N * K
        idx = np.arange(n_all, dtype=np.int64) if idx is None else np.asarray(idx, np.int64)
        if not len(idx):
            e = (np.zeros(0, np.int16), np.zeros(0, np.uint8), np.zeros((0, 6), np.float32), np.zeros(0, np.uint8))
            return (*e, {}) if ext else e
        outs = {}
        for c0 in range(0, len(idx), chunk):
            ii = idx[c0:c0 + chunk]
            ri = U(np.ascontiguousarray(ii.astype(np.uint32)))
            pid = ri // K; k = ri % K
            ug = lambda j: dr.gather(F, self.US[j], ri)
            p, nn, (t, bv, n) = self.patch_point(pid, ug(0), ug(1))
            wl = self.dir_in_bin(k // KAPPA, ug(2), ug(3))
            w = t * wl.x + bv * wl.y + n * wl.z
            ok = dr.dot(w, nn) > 1e-3
            o = p + nn * 1e-4
            si = self.scene.ray_intersect(mi.Ray3f(o, w), ok)
            sid = self.shape_id(si)
            valid = ok & si.is_valid()
            # historical address (unchanged statements)
            ph, front = self.patch_of(si, sid, -w)
            tt = dr.select(valid, si.t, 30.0)
            # CSA
            gid = dr.gather(U, self.FOFF, sid, valid) + si.prim_index
            ci = dr.gather(I32, self.CIDX, gid, valid)
            co = valid & (ci >= 0)
            o64 = (F64(o.x), F64(o.y), F64(o.z)); w64 = (F64(w.x), F64(w.y), F64(w.z))
            d_r, _, _ = self._test(self._tri(ci, co), o64, w64)
            pass_r = co & (d_r <= self.co.eps_x)
            # candidates: every member of the reported primitive's coincidence component whose triangle contains the ray's plane
            # intersection within EPS_X; canonical = smallest key, key = global id, +2^31 if the candidate does not face the ray
            # (a ray meets the side of a surface that faces it; back-to-back coincident triangles keep the facing one)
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
            # canonical address only where a tie exists (two or more candidates) or the report failed its own test; a reported
            # primitive that is the only candidate keeps the historical address and end point bit for bit
            have = co & (bestc >= 0) & ((npass >= 2) | resid)
            # canonical address (records with a coincident hit and at least one passing candidate)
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
            e = o + w * tq
            flags = dr.select(co, U(1), U(0)) | dr.select(have & (bestg != gid), U(2), U(0)) | dr.select(resid, U(4), U(0)) \
                | dr.select(co & (npass >= 2), U(8), U(0))
            vals = dict(hit=hit, bin=bh, ox=o.x, oy=o.y, oz=o.z, ex=e.x, ey=e.y, ez=e.z, flags=flags)
            if ext:
                vals.update(sid=sid, prim=si.prim_index, gid=dr.select(valid, gid, BIG), canon=dr.select(have, bestg, gid), t=si.t,
                            hist=dr.select(valid & (ph >= 0), ph, I32(-1)), wx=w.x, wy=w.y, wz=w.z, npass=npass, tc=bestt,
                            have=have, valid=valid, front_c=front_c, front=front, sid_c=sid_c, xcx=x_c.x, xcy=x_c.y, xcz=x_c.z,
                            ph_c=ph_c)
            if keep is not None:
                vals = {kk: vv for kk, vv in vals.items() if kk in base or kk in keep}
            dr.eval(*vals.values()); dr.sync_thread()
            for kk, vv in vals.items():
                outs.setdefault(kk, []).append(np.asarray(vv).copy())
        o_ = {k: np.concatenate(v) for k, v in outs.items()}
        hit = o_['hit'].astype(np.int16); bh = o_['bin'].astype(np.uint8)
        seg = np.stack([o_[k] for k in ('ox', 'oy', 'oz', 'ex', 'ey', 'ez')], 1).astype(np.float32)
        flags = o_['flags'].astype(np.uint8)
        if ext:
            return hit, bh, seg, flags, {k: v for k, v in o_.items() if k not in base or k in ('ox', 'oy', 'oz')}
        return hit, bh, seg, flags
