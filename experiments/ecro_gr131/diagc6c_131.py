"""WL131 post-hoc root-cause diagnostic for the frozen C6 failure (read-only; owner instruction 2026-12-14).

A. Stage trace of given rays (the uncovered rays of diagc6_131 part 1): historical hit primitive / point / normal / side,
   coincidence component and every candidate's float64 test, CSA canonical choice, canonical end point, object-frame
   transform, B1 lookup inputs (face class, 25 cm cell, fallback step dz) and output, and factorial lookups that swap one
   input at a time (point, side, primitive) between the historical and canonical paths.
B. Whole-bank physical ownership audit of the native relation (512 rays x every patch) for the historical and the B1-Q
   address: primitive correspondence (the addressed patch owns a piece cut from the addressing primitive), end-point
   ownership (the record end point lies on such a piece, float64 point-triangle distance), side identity (patch side = the
   side the addressing primitive shows the ray). Counted by flag class.
python diagc6c_131.py OUT.json CASE [PART1.json]"""
import envb1_131 as EB  # noqa: F401  (must be first)
import json
import sys

import numpy as np

import adapt131 as AD

TOL_ON = 1e-5      # end point on a piece: point-triangle distance (m); float32 world positions of ~5 m scenes: ulp ~5e-7


def trace(ctx, o, w, ok):
    """Copy of adapt131._csa_receiver with every intermediate exported (numpy)."""
    mi, dr = AD.ctx_mi_dr()
    F, U, I32, F64 = mi.Float, mi.UInt32, mi.Int32, mi.Float64
    si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
    sid = ctx.shape_id(si)
    valid = ok & si.is_valid()
    ph, front = ctx.patch_of(si, sid, -w)
    gid = dr.gather(U, ctx.FOFF, sid, valid) + si.prim_index
    ci = dr.gather(I32, ctx.CIDX, gid, valid)
    co = valid & (ci >= 0)
    o64 = (F64(o.x), F64(o.y), F64(o.z)); w64 = (F64(w.x), F64(w.y), F64(w.z))
    d_r, t_r, _ = ctx._test(ctx._tri(ci, co), o64, w64)
    pass_r = co & (d_r <= ctx.co.eps_x)
    BIG = U(0xFFFFFFFF)
    npass = I32(0); bestk = BIG; bestg = BIG; bestc = I32(-1); bestt = F64(0.0)
    bnx, bny, bnz = F64(0.0), F64(0.0), F64(0.0)
    comp = dr.gather(I32, ctx.CCOMP, ci, co)
    off = dr.gather(I32, ctx.CCOFF, comp, co); cnt = dr.gather(I32, ctx.CCCNT, comp, co)
    for j in range(ctx.co.MAXC):
        act = co & (I32(j) < cnt)
        pc = dr.gather(I32, ctx.CCMEM, off + j, act)
        d_c, t_c, n_c = ctx._test(ctx._tri(pc, act), o64, w64)
        pass_c = act & (d_c <= ctx.co.eps_x)
        npass += dr.select(pass_c, I32(1), I32(0))
        g_c = dr.gather(U, ctx.CGID, U(dr.maximum(pc, 0)), act)
        facing = (n_c[0] * w64[0] + n_c[1] * w64[1] + n_c[2] * w64[2]) < 0
        k_c = g_c + dr.select(facing, U(0), U(0x80000000))
        take = pass_c & (k_c < bestk)
        bestk = dr.select(take, k_c, bestk); bestg = dr.select(take, g_c, bestg); bestc = dr.select(take, pc, bestc)
        bestt = dr.select(take, t_c, bestt)
        bnx = dr.select(take, n_c[0], bnx); bny = dr.select(take, n_c[1], bny); bnz = dr.select(take, n_c[2], bnz)
    resid = co & ~pass_r
    have = co & (bestc >= 0) & ((npass >= 2) | resid)
    sid_c = dr.gather(U, ctx.CTOBJ, U(dr.maximum(bestc, 0)), have)
    tri_c = dr.select(have, bestg, gid)
    tc32 = F(bestt)
    pc_w = o + w * tc32
    x_c = ctx.to_object(sid_c, pc_w)
    x_h = ctx.to_object(sid, si.p)
    front_c = (F(bnx) * (-w.x) + F(bny) * (-w.y) + F(bnz) * (-w.z)) > 0
    ph_c = ctx._lookup(sid_c, tri_c, x_c, front_c, have)
    # factorial swaps (on rays with a canonical address)
    L = lambda s_, t_, x_, f_: ctx._lookup(s_, t_, x_, f_, have)
    sw_point = L(sid_c, tri_c, x_h, front_c)          # canonical except point := historical point
    sw_side = L(sid_c, tri_c, x_c, front)             # canonical except side := historical side
    sw_both = L(sid_c, tri_c, x_h, front)             # canonical primitive with historical point and side
    sw_prim = L(sid, gid, x_c, front_c)               # canonical point and side with the reported primitive
    cls_h = dr.gather(U, ctx.FCLS, gid, valid); cls_c = dr.gather(U, ctx.FCLS, tri_c, have)
    vals = dict(valid=valid, sid=sid, gid=gid, ph=ph, front=front, t_si=si.t, px=si.p.x, py=si.p.y, pz=si.p.z,
                nx=si.n.x, ny=si.n.y, nz=si.n.z, ci=ci, co=co, d_r=d_r, t_r=t_r, pass_r=pass_r, npass=npass, have=have,
                bestg=bestg, bestt=bestt, bnx=bnx, bny=bny, bnz=bnz, sid_c=sid_c, tri_c=tri_c, front_c=front_c, ph_c=ph_c,
                xhx=x_h.x, xhy=x_h.y, xhz=x_h.z, xcx=x_c.x, xcy=x_c.y, xcz=x_c.z, ecx=pc_w.x, ecy=pc_w.y, ecz=pc_w.z,
                sw_point=sw_point, sw_side=sw_side, sw_both=sw_both, sw_prim=sw_prim, cls_h=cls_h, cls_c=cls_c,
                ox=o.x, oy=o.y, oz=o.z, wx=w.x, wy=w.y, wz=w.z)
    dr.eval(*vals.values()); dr.sync_thread()
    return {k: np.asarray(v).copy() for k, v in vals.items()}


def rays(ctx, pid, k):
    mi, dr = AD.ctx_mi_dr()
    F, U = mi.Float, mi.UInt32
    u = ctx.u_state_np[:, 0]
    pp = U(pid.astype(np.uint32)); bb = U((k // 8).astype(np.uint32))
    g = lambda a: F(np.ascontiguousarray(a, dtype=np.float32))
    p, nn, (t, bv, nz) = ctx.patch_point(pp, g(u[0][k]), g(u[1][k]))
    wl = ctx.dir_in_bin(bb, g(u[2][k]), g(u[3][k]))
    w = t * wl.x + bv * wl.y + nz * wl.z
    ok = dr.dot(w, nn) > 1e-3
    o = p + nn * 1e-4
    return o, w, ok


def lookup_detail(tab, cls, x):
    """CPU replay of the lookup's cell search: c0 along the class axis, fractional position in the cell, which dz matched."""
    cell = float(tab.cell)
    ax = cls // 2
    xa = x[np.arange(len(x)), ax]
    c0 = np.floor(xa / cell)
    return dict(axis=ax, x_axis=xa, frac_in_cell=xa / cell - c0, c0_axis=c0)


def pt_tri_dist(p, a, e1, e2):
    """float64 point-triangle distance (Ericson closest point), vectorised."""
    b = a + e1; c = a + e2
    ab, ac, ap = e1, e2, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    q = np.empty_like(p)
    den = va + vb + vc
    v_ = vb / np.where(den == 0, 1, den); w_ = vc / np.where(den == 0, 1, den)
    q[:] = a + ab * v_[:, None] + ac * w_[:, None]
    m = (d1 <= 0) & (d2 <= 0); q[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3); q[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6); q[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~((d1 <= 0) & (d2 <= 0)) & ~((d3 >= 0) & (d4 <= d3))
    t = d1 / np.where(d1 - d3 == 0, 1, d1 - d3); q[m] = (a + ab * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~((d1 <= 0) & (d2 <= 0)) & ~((d6 >= 0) & (d5 <= d6))
    t = d2 / np.where(d2 - d6 == 0, 1, d2 - d6); q[m] = (a + ac * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~((d3 >= 0) & (d4 <= d3)) & ~((d6 >= 0) & (d5 <= d6))
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1, (d4 - d3) + (d5 - d6)); q[m] = (b + (c - b) * t[:, None])[m]
    return np.linalg.norm(p - q, axis=1)


class Owner:
    """Pieces grouped by (patch, source triangle) in the world frame at the current (identity) pose."""

    def __init__(self, w, tri_glob):
        self.V0, self.E1, self.E2 = (np.asarray(x, np.float64) for x in (w.T_V0, w.T_E1, w.T_E2))
        self.pid = np.asarray(w.T_PID, np.int64); self.tri = np.asarray(tri_glob, np.int64)
        self.side = np.asarray(w.PSIDE, np.int64)
        key = self.pid * (int(self.tri.max()) + 2) + self.tri
        self.M = int(self.tri.max()) + 2
        o = np.argsort(key, kind="stable")
        self.key, self.ord = key[o], o

    def check(self, patch, tri, e, front):
        """Per ray: has_piece (patch owns a piece of tri), dist (min end-point distance to those pieces; inf if none),
        side_ok (patch side matches the side the primitive shows the ray)."""
        n = len(patch)
        k = patch * self.M + tri
        lo = np.searchsorted(self.key, k, "left"); hi = np.searchsorted(self.key, k, "right")
        has = hi > lo
        dist = np.full(n, np.inf)
        cnt = hi - lo
        for j in range(int(cnt.max()) if n else 0):
            m = cnt > j
            pc = self.ord[lo[m] + j]
            d = pt_tri_dist(e[m], self.V0[pc], self.E1[pc], self.E2[pc])
            dist[m] = np.minimum(dist[m], d)
        side_ok = self.side[np.maximum(patch, 0)] == np.where(front, 1, -1)
        return has, dist, side_ok


def audit(ctx, st, N, chunk_p=2048):
    import carrier129 as C
    w = C.transform_tables(st["tab"], ctx.objs, ctx.poser.poses)
    own = Owner(w, st["tab"].T_TRI)
    tot = {}

    def add(key, v):
        tot[key] = tot.get(key, 0) + int(v)
    examples = []
    for p0 in range(0, N, chunk_p):
        pid = np.repeat(np.arange(p0, min(N, p0 + chunk_p)), 512); k = np.tile(np.arange(512), min(N, p0 + chunk_p) - p0)
        o, w_, ok = rays(ctx, pid, k)
        T = trace(ctx, o, w_, ok)
        hv = T["valid"] & (T["ph"] >= 0)
        have = T["have"].astype(bool)
        # historical address: reported primitive, renderer hit point, renderer side
        eh = np.stack([T["px"], T["py"], T["pz"]], 1).astype(np.float64)
        has_h, d_h, s_h = own.check(np.maximum(T["ph"], 0).astype(np.int64), T["gid"].astype(np.int64), eh, T["front"].astype(bool))
        # B1-Q address: canonical primitive / end point / side where have, else historical
        ph_q = np.where(have, T["ph_c"], T["ph"]).astype(np.int64)
        tri_q = np.where(have, T["tri_c"], T["gid"]).astype(np.int64)
        e_c = np.stack([T["ecx"], T["ecy"], T["ecz"]], 1).astype(np.float64)
        eq = np.where(have[:, None], e_c, eh)
        fq = np.where(have, T["front_c"], T["front"]).astype(bool)
        hq = T["valid"] & (ph_q >= 0)
        has_q, d_q, s_q = own.check(np.maximum(ph_q, 0), tri_q, eq, fq)
        ok_h = has_h & (d_h <= TOL_ON) & s_h
        ok_q = has_q & (d_q <= TOL_ON) & s_q
        for cls, m in (("all", np.ones(len(hv), bool)), ("coincident", T["co"].astype(bool)), ("canonical_address", have)):
            add(f"{cls}/hits_hist", (hv & m).sum()); add(f"{cls}/hits_q", (hq & m).sum())
            add(f"{cls}/hist_fail", (hv & m & ~ok_h).sum()); add(f"{cls}/q_fail", (hq & m & ~ok_q).sum())
            add(f"{cls}/q_fail_no_piece", (hq & m & ~has_q).sum())
            add(f"{cls}/q_fail_off_piece", (hq & m & has_q & (d_q > TOL_ON)).sum())
            add(f"{cls}/q_fail_side", (hq & m & has_q & (d_q <= TOL_ON) & ~s_q).sum())
            add(f"{cls}/hist_fail_no_piece", (hv & m & ~has_h).sum())
            add(f"{cls}/hist_fail_off_piece", (hv & m & has_h & (d_h > TOL_ON)).sum())
            add(f"{cls}/hist_fail_side", (hv & m & has_h & (d_h <= TOL_ON) & ~s_h).sum())
        add("valid_without_patch_hist", (T["valid"] & (T["ph"] < 0)).sum())
        add("valid_without_patch_q", (T["valid"] & (ph_q < 0)).sum())
        # canonical lookup vs the lookup of its own inputs with the historical point/side, on failing canonical rays
        fq_m = hq & have & ~ok_q
        add("q_fail_canonical/equal_sw_point", (fq_m & (T["sw_point"] == T["ph_c"])).sum())
        add("q_fail_canonical/equal_sw_side", (fq_m & (T["sw_side"] == T["ph_c"])).sum())
        add("q_fail_canonical/front_c_ne_front_same_tri", (fq_m & (T["tri_c"] == T["gid"]) & (T["front_c"] != T["front"])).sum())
        add("canonical_same_tri/front_c_ne_front", (have & (T["tri_c"] == T["gid"]) & (T["front_c"] != T["front"])).sum())
        add("canonical_same_tri", (have & (T["tri_c"] == T["gid"])).sum())
        for i in np.flatnonzero(hq & ~ok_q)[: max(0, 30 - len(examples))]:
            examples.append(dict(recv=int(pid[i]), k=int(k[i]), have=bool(have[i]), gid=int(T["gid"][i]), tri_c=int(T["tri_c"][i]),
                                 ph=int(T["ph"][i]), ph_q=int(ph_q[i]), front=bool(T["front"][i]), front_c=bool(T["front_c"][i]),
                                 has_piece=bool(has_q[i]), dist=float(d_q[i]), side_ok=bool(s_q[i]),
                                 hist_ok=bool(ok_h[i]), hist_dist=float(d_h[i])))
    return dict(tol_on=TOL_ON, counts=tot, examples=examples)


def main():
    out, case = sys.argv[1], sys.argv[2]
    part1 = sys.argv[3] if len(sys.argv) > 3 else None
    st = EB.build(case); ctx = st["ctx"]; N = int(ctx.N)
    res = dict(case=case, N=N, eps_x=float(ctx.co.eps_x), cell=float(st["tab"].cell))
    if part1:
        P = json.load(open(part1))
        ray = np.array([r["ray"] for r in P["rays"]], np.int64)
        if len(ray):
            pid, k = ray // 512, ray % 512
            o, w, ok = rays(ctx, pid, k)
            T = trace(ctx, o, w, ok)
            xh = np.stack([T["xhx"], T["xhy"], T["xhz"]], 1).astype(np.float64)
            xc = np.stack([T["xcx"], T["xcy"], T["xcz"]], 1).astype(np.float64)
            LH = lookup_detail(st["tab"], T["cls_h"].astype(np.int64), xh)
            LC = lookup_detail(st["tab"], T["cls_c"].astype(np.int64), xc)
            rows = []
            for j in range(len(ray)):
                rows.append({kk: (v[j].item() if hasattr(v[j], "item") else v[j]) for kk, v in T.items()}
                            | dict(ray=int(ray[j]), recv=int(pid[j]), k=int(k[j]), hist_axis=int(LH["axis"][j]), hist_x_axis=float(LH["x_axis"][j]),
                                   hist_frac=float(LH["frac_in_cell"][j]), hist_c0=float(LH["c0_axis"][j]), can_x_axis=float(LC["x_axis"][j]),
                                   can_frac=float(LC["frac_in_cell"][j]), can_c0=float(LC["c0_axis"][j]),
                                   x_h_minus_x_c=float(np.linalg.norm(xh[j] - xc[j]))))
            res["trace"] = rows
    res["audit"] = audit(ctx, st, N)
    print(json.dumps(dict(case=case, counts=res["audit"]["counts"]), indent=1))
    open(out, "w").write(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


if __name__ == "__main__":
    main()
