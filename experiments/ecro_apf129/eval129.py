"""WL129 common-domain physical coupling evaluation (Module E).

A candidate carrier is evaluated as a physical coupling operator on a carrier-independent query domain:
  queries   x_q on physical surfaces (object, triangle, object-frame point, geometric normal, side), with a query frame built by the
            mesh102 frame rule from the true face normal in the object frame (transformed with the object);
  bins      the 64 native equal-solid-angle bins, but in the QUERY frame;
  quantity  C[f](x_q, b') = integral over query bin b' of L_in(x_q, w) cos(theta_q) dw, where L_in(x_q, w) = f(y, -w) at the first
            hit y of the ray (x_q, w), f an outgoing radiance field on surfaces.
Terms (common random numbers where possible):
  REF      C_ref[f]            pointwise reference (R rays per query bin, two independent halves)
  PROJ     C_ref[P_c f]        same rays; the field replaced by the candidate's projection P_c f (patch x bin means)
  DENSE    R(E1_dense[P_c f])  readout at x_q of the receiver-patch incident table gathered with dense relation rays
  NATIVE   R(E1_c[P_c f])      readout of the incident table gathered with the candidate's own relation (512 rays / patch)
  total = NATIVE - REF = (NATIVE - DENSE) relation + (DENSE - PROJ) readout + (PROJ - REF) projection.
The readout R is the piecewise-constant interpretation of the incident table: L_c(w) = E1[p, bin_p(w)] / (zbar_b dOmega) on the
receiver patch's hemisphere (zero below it), integrated over the query bin by a fixed 4 x 4 quadrature.
Relation statements are pt114a.state_rays' (origin = patch point + 1e-4 patch normal, direction in the patch-frame bin, accepted
if w . n_patch > 1e-3, hit -> (patch, bin) at the hit); weights cos dOmega / kappa from each ray's own cosine.
"""
import math

import numpy as np

import ctx129 as X

P, mi, dr = X.P, X.mi, X.dr
F, U, I32, F64 = P.F, P.U, P.I32, P.F64
fl = P.fl
S = P.S
NB, NZ, NPHI = S.NB, S.NZ, S.NPHI
DOMEGA = 2 * math.pi / NB
ZBAR = (np.arange(NB) // NPHI + 0.5) / NZ                   # mean cosine of each bin (uniform z within a ring)


# ---------------------------------------------------------------------------------------------------------------- surface
def surface_ref(ctx, ray, active, return_front=False):
    """Carrier-independent first hit: pt114a.surface's two-sided handling without a patch lookup. A hit is valid if it is a front
    face, or a back face of an object that owns a back side (two-sided and open). The returned si is flipped to face the ray
    origin; return_front=True also returns the ORIGINAL (unflipped) side test, needed for any patch lookup (Amendment 2)."""
    si = ctx.scene.ray_intersect(ray, active)
    sid = ctx.shape_id(si)
    front = dr.dot(si.n, -ray.d) > 0
    back_ok = dr.gather(mi.Bool, ctx.HASBACK, sid, si.is_valid())
    ok = mi.Bool(active) & si.is_valid() & (front | back_ok)
    flip = ~front
    si.n = dr.select(flip, -si.n, si.n)
    si.sh_frame = mi.Frame3f(dr.select(flip, -si.sh_frame.n, si.sh_frame.n))
    si.wi = si.to_local(-ray.d)
    if return_front:
        return si, sid, ok, front
    return si, sid, ok


def install_hasback(ctx):
    ctx.HASBACK = mi.Bool(np.array([len(o.sides) == 2 for o in ctx.objs], bool))


# ---------------------------------------------------------------------------------------------------------------- fields
class Field:
    """Outgoing radiance field f(y, w_o) on surfaces, evaluated at a (flipped) surface interaction whose si.wi points to w_o."""
    name = 'field'
    stochastic = False

    def eval(self, ctx, si, sid, ok, rng):
        raise NotImplementedError


class Uniform(Field):
    name = 'diffuse'

    def eval(self, ctx, si, sid, ok, rng):
        return dr.select(ok, mi.Color3f(1.0), mi.Color3f(0.0))


class Spot(Field):
    name = 'spot'

    def __init__(self, center, sigma):
        self.c = mi.Point3f(*[float(v) for v in center]); self.k = -0.5 / sigma ** 2

    def eval(self, ctx, si, sid, ok, rng):
        v = dr.exp(dr.squared_norm(si.p - self.c) * self.k)
        return dr.select(ok, mi.Color3f(v), mi.Color3f(0.0))


class Lobe(Field):
    name = 'lobe'

    def __init__(self, d0, kappa):
        d0 = np.asarray(d0, np.float64); d0 /= np.linalg.norm(d0)
        self.d = mi.Vector3f(*[float(v) for v in d0]); self.kappa = float(kappa)

    def eval(self, ctx, si, sid, ok, rng):
        wo = si.to_world(si.wi)
        v = dr.exp((dr.dot(wo, self.d) - 1.0) * self.kappa)
        return dr.select(ok, mi.Color3f(v), mi.Color3f(0.0))


class Subset(Field):
    """f = 1 on the listed objects only."""
    name = 'subset'

    def __init__(self, mask):
        self.mask = mi.Bool(np.asarray(mask, bool))

    def eval(self, ctx, si, sid, ok, rng):
        m = ok & dr.gather(mi.Bool, self.mask, sid, ok)
        return dr.select(m, mi.Color3f(1.0), mi.Color3f(0.0))


class Physical(Field):
    """First-event outgoing radiance: direct light reflected at y toward w_o. Area emitters: Balance MIS of one emitter sample and
    one BSDF sample (BSDF hit on an emitter counted with the complementary weight); delta emitters: NEE only. Non-delta lobes, the
    flipped shading frame and wo.z > 1e-6 as pt114a.nee / WL118J."""
    name = 'physical'
    stochastic = True

    def eval(self, ctx, si, sid, ok, rng):
        scene = ctx.scene
        bsdf = si.bsdf()
        bc = ctx.bctx
        ds, ew = scene.sample_emitter_direction(si, mi.Point2f(rng.next_float32(), rng.next_float32()), True, ok)
        wo = si.to_local(ds.d)
        on = ok & (ds.pdf > 0) & (wo.z > 1e-6)
        fv, pb = bsdf.eval_pdf(bc, si, dr.select(on, wo, mi.Vector3f(0, 0, 1)), on)
        delta = ds.delta
        wl = dr.select(delta, 1.0, ds.pdf / dr.maximum(ds.pdf + pb, 1e-30))
        c = dr.select(on, fv * ew * wl, 0.0)
        # BSDF strategy
        bs, w = bsdf.sample(bc, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), ok)
        val = ok & (bs.pdf > 0) & (dr.max(w) > 0) & (bs.wo.z > 1e-6) & ~mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
        ray = si.spawn_ray(si.to_world(bs.wo))
        s2 = scene.ray_intersect(ray, val)
        em = s2.emitter(scene, val)
        hit = val & s2.is_valid() & _not_null(em)
        prev = dr.zeros(mi.Interaction3f); prev.p = si.p
        dsm = mi.DirectionSample3f(scene, s2, prev)
        pl = scene.pdf_emitter_direction(prev, dsm, hit)
        wb = bs.pdf / dr.maximum(bs.pdf + pl, 1e-30)
        c += dr.select(hit, w * em.eval(s2, hit) * wb, 0.0)
        return c


def _not_null(em):
    if hasattr(dr, 'neq'):
        return dr.neq(em, None)
    return em != None  # noqa: E711


# ---------------------------------------------------------------------------------------------------------------- queries
def make_queries(objs, n, seed, sides=True):
    """Area-uniform stratified query points over all surfaces (each owned side counted with the object's area)."""
    import carrier129 as C
    areas = np.array([C.face_normals(o.V, o.F)[1].sum() for o in objs])
    side_area = np.array([a * len(o.sides) for a, o in zip(areas, objs)]) if sides else areas
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + rng.random(n)) / n * side_area.sum()
    cs = np.cumsum(side_area)
    oid = np.minimum(np.searchsorted(cs, u, side='right'), len(objs) - 1)
    Q = dict(obj=[], tri=[], x=[], n=[], side=[])
    for k in np.unique(oid):
        m = np.nonzero(oid == k)[0]
        o = objs[k]
        fn, ar = C.face_normals(o.V, o.F)
        cdf = np.cumsum(ar)
        ti = np.minimum(np.searchsorted(cdf, rng.random(len(m)) * cdf[-1], side='right'), len(ar) - 1)
        r1, r2 = rng.random(len(m)), rng.random(len(m))
        s1 = np.sqrt(r1); b0, b1 = 1 - s1, s1 * (1 - r2)
        x = b0[:, None] * o.V[o.F[ti, 0]] + b1[:, None] * o.V[o.F[ti, 1]] + (1 - b0 - b1)[:, None] * o.V[o.F[ti, 2]]
        side = np.ones(len(m), np.int64)
        if len(o.sides) == 2:
            side = np.where(rng.random(len(m)) < 0.5, 1, -1)
        Q['obj'].append(np.full(len(m), k)); Q['tri'].append(ti); Q['x'].append(x); Q['n'].append(fn[ti] * side[:, None])
        Q['side'].append(side)
    return {k: np.concatenate(v) for k, v in Q.items()}


def query_frames(Qn_world):
    """mesh102 frame rule on the (world) query normal: t = the axis least aligned with n projected off n."""
    n = Qn_world / np.linalg.norm(Qn_world, axis=1, keepdims=True)
    e = np.eye(3)[np.argmin(np.abs(n), 1)]
    t = e - n * np.einsum('ij,ij->i', n, e)[:, None]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return t, np.cross(n, t), n


def world_queries(Q, poses):
    R = np.stack([p[0] for p in poses]); t = np.stack([p[1] for p in poses])
    o = Q['obj']
    xw = np.einsum('nij,nj->ni', R[o], Q['x']) + t[o]
    nw = np.einsum('nij,nj->ni', R[o], Q['n'])
    # query tangent from the OBJECT-frame normal (persistent), rotated into the world
    T0, B0, _ = query_frames(Q['n'])
    return xw, nw / np.linalg.norm(nw, axis=1, keepdims=True), np.einsum('nij,nj->ni', R[o], T0), np.einsum('nij,nj->ni', R[o], B0)


# ---------------------------------------------------------------------------------------------------------------- reference
def reference(ctx, field, xw, frames, R, seed, chunk_lanes=1 << 22):
    """C_ref[f] and C_ref[P f] for a list of projected tables (common rays). frames = (T, B, N) world [Q,3] each.
    Returns dict name -> [2, Q, NB, 3] (two independent halves of R/2 rays each), name 'ref' for f itself."""
    Tq, Bq, Nq = frames
    nq = len(xw)
    per_q = NB * R
    qc = max(1, chunk_lanes // per_q)
    out = None
    for q0 in range(0, nq, qc):
        q1 = min(nq, q0 + qc); m = q1 - q0
        n = m * per_q
        lane = dr.arange(U, n)
        qi = lane // per_q; rem = lane % per_q; bn = rem // R; r = rem % R
        rng = mi.PCG32(size=n, initstate=dr.opaque(mi.UInt64, seed * 1000003 + q0), initseq=mi.UInt64(0))
        g = lambda arr, k: dr.gather(F, fl(arr[q0:q1]), qi * 3 + k)
        t = mi.Vector3f(g(Tq, 0), g(Tq, 1), g(Tq, 2)); b = mi.Vector3f(g(Bq, 0), g(Bq, 1), g(Bq, 2))
        nn = mi.Vector3f(g(Nq, 0), g(Nq, 1), g(Nq, 2))
        o = mi.Point3f(g(xw, 0), g(xw, 1), g(xw, 2)) + nn * 1e-4
        loc = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32())
        w = t * loc.x + b * loc.y + nn * loc.z
        ray = mi.Ray3f(o, w)
        si, sid, ok, front0 = surface_ref(ctx, ray, mi.Bool(True), return_front=True)
        wgt = loc.z * (DOMEGA / (R // 2))
        vals = {'ref': field.eval(ctx, si, sid, ok, rng) * wgt}
        if getattr(ctx, 'proj_tables', None):
            # si.n is flipped toward the ray origin, so patch_of's side test (si.n . arg > 0) must be given the direction that
            # reproduces the original side: -w on a front hit, w on a back hit (Amendment 2; the unflipped test is front0)
            pid, front = ctx.patch_of(si, sid, dr.select(front0, -w, w))
            okp = ok & (pid >= 0)
            pu = U(dr.maximum(pid, 0))
            x_, y_, z_ = [dr.dot(-w, a) for a in ctx.patch_frame(pu)]
            slot = pu * NB + ctx.bin_of(x_, y_, z_)
            for name, buf in ctx.proj_tables.items():
                vals[name] = mi.Color3f(*(dr.gather(F, buf, slot * 3 + c, okp) for c in range(3))) * wgt
        half = (r >= R // 2)
        idx = (dr.select(half, dr.opaque(U, m), U(0)) + qi) * NB + bn
        res = {}
        for name, c in vals.items():
            res[name] = np.stack([_scatter(ch, idx, 2 * m * NB) for ch in (c.x, c.y, c.z)], -1).reshape(2, m, NB, 3)
        if out is None:
            out = {k: [] for k in res}
        for k, v in res.items():
            out[k].append(v)
    return {k: np.concatenate(v, 1) for k, v in out.items()}


def _scatter(v, idx, n):
    buf = dr.zeros(F64, n)
    dr.scatter_reduce(dr.ReduceOp.Add, buf, F64(v), idx)
    dr.eval(buf)
    return np.asarray(buf)


# ---------------------------------------------------------------------------------------------------------------- projection
def project(ctx, field, S_, seed, chunk_lanes=1 << 22):
    """P_c f [N, NB, 3]: mean of f over area-uniform points of the patch and directions uniform in the patch-frame bin.
    A direction below the piece's own surface (one-sided) gives f = 0 by the reference's validity rule."""
    ns = ctx.N * NB
    tot = np.zeros((ns, 3)); cnt = np.zeros(ns)
    per = max(1, chunk_lanes // ns) if ns < chunk_lanes else 1
    done = 0
    launch = 0
    while done < S_:
        bb = min(per, S_ - done)
        for s0 in range(0, ns, chunk_lanes if ns > chunk_lanes else ns):
            s1 = min(ns, s0 + (chunk_lanes if ns > chunk_lanes else ns))
            n = (s1 - s0) * bb
            lane = dr.arange(U, n)
            slot = dr.opaque(U, s0) + lane % dr.opaque(U, s1 - s0)
            pid = slot // NB; bn = slot % NB
            rng = mi.PCG32(size=n, initstate=dr.opaque(mi.UInt64, seed * 1000003 + launch), initseq=mi.UInt64(0)); launch += 1
            p, nn, (t, b, n_) = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
            loc = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32())
            w = t * loc.x + b * loc.y + n_ * loc.z
            # evaluate f at the point: a ray from just outside along w hitting the point (pt114a probe convention)
            ray = mi.Ray3f(p + w * 2e-3, -w)
            si, sid, ok = surface_ref(ctx, ray, mi.Bool(True))
            ok &= dr.norm(si.p - p) < 1e-3
            c = field.eval(ctx, si, sid, ok, rng)
            for k, ch in enumerate((c.x, c.y, c.z)):
                tot[s0:s1, k] += _scatter(ch, slot - dr.opaque(U, s0), s1 - s0)
            cnt[s0:s1] += bb
        done += bb
    return (tot / np.maximum(cnt, 1)[:, None]).reshape(ctx.N, NB, 3)


# ---------------------------------------------------------------------------------------------------------------- relation
def relation(ctx, kappa, offsets, pids=None, chunk_lanes=1 << 22):
    """Generalised pt114a.state_rays: per patch kappa rays per bin with per-ray offsets (u0, u1, u2, u3) given as an array
    [4, n_patch_or_1, NB * kappa], or an int seed for iid offsets drawn on the GPU. Returns (hit [n, K] int32, hbin [n, K] uint8, z [n, K] float32) for the patches `pids`."""
    pids = np.arange(ctx.N) if pids is None else np.asarray(pids)
    K = NB * kappa
    out_h, out_b, out_z = [], [], []
    pc = max(1, chunk_lanes // K)
    for c0 in range(0, len(pids), pc):
        pp = pids[c0:c0 + pc]
        m = len(pp)
        lane = dr.arange(U, m * K)
        li = lane // K; k = lane % K
        pid = dr.gather(U, U(pp.astype(np.uint32)), li)
        if isinstance(offsets, int):                      # iid per-ray offsets generated on the GPU from a seed
            rng = mi.PCG32(size=m * K, initstate=dr.opaque(mi.UInt64, offsets * 1000003 + c0), initseq=mi.UInt64(0))
            us = [rng.next_float32() for _ in range(4)]
            ug = lambda j: us[j]
        elif offsets.shape[1] == 1:
            ug = lambda j: dr.gather(F, fl(offsets[j, 0]), k)
        else:
            sub = offsets[:, c0:c0 + pc]
            ug = lambda j: dr.gather(F, fl(sub[j]), lane)
        p, nn, (t, bv, n) = ctx.patch_point(pid, ug(0), ug(1))
        wl = ctx.dir_in_bin(k // kappa, ug(2), ug(3))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = ctx.scene.ray_intersect(mi.Ray3f(o, w), ok)
        sid = ctx.shape_id(si)
        ph, bh = ctx.patch_bin(si, sid, -w)
        valid = ok & si.is_valid()
        hit = dr.select(valid & (ph >= 0), ph, I32(-1))
        vals = [hit, bh, wl.z]
        dr.eval(vals); dr.sync_thread()
        out_h.append(np.asarray(vals[0]).reshape(m, K)); out_b.append(np.asarray(vals[1]).astype(np.uint8).reshape(m, K))
        out_z.append(np.asarray(vals[2]).reshape(m, K))
    return np.concatenate(out_h), np.concatenate(out_b), np.concatenate(out_z)


def relation_E1(ctx, kappa, offsets, tables, pids=None, chunk_lanes=1 << 22):
    """Streaming form of gather(relation(...)): E1 [n, NB, 3] for every table in `tables` without holding all rays."""
    pids = np.arange(ctx.N) if pids is None else np.asarray(pids)
    K = NB * kappa
    pc = max(1, chunk_lanes // K)
    outs = [[] for _ in tables]
    for c0 in range(0, len(pids), pc):
        sub = offsets if isinstance(offsets, int) or offsets.shape[1] == 1 else offsets[:, c0:c0 + pc]
        if isinstance(offsets, int):
            sub = offsets * 7919 + c0
        h, b, z = relation(ctx, kappa, sub, pids[c0:c0 + pc], chunk_lanes)
        for k, t in enumerate(tables):
            outs[k].append(gather(h, b, z, kappa, t))
    return [np.concatenate(o) for o in outs]


def gather(hit, hbin, z, kappa, table):
    """E1[p, b] = sum over the bin's rays of cos dOmega / kappa * table[hit, hbin] -> [n, NB, 3]."""
    n, K = hit.shape
    w = (z * (DOMEGA / kappa)).astype(np.float64)
    v = table[np.maximum(hit, 0), hbin] * (w * (hit >= 0))[..., None]
    return v.reshape(n, NB, kappa, 3).sum(2)


def control_offsets(kind, n, seed, kappa=8):
    """R-Control ray placement on an unchanged support at the native budget (NB * kappa rays per patch).
    kind: 'iid'  independent uniform offsets per patch and ray;
          'S'    spatial (u0, u1) jittered-stratified over kappa strata (2 x kappa/2) per bin, angular iid;
          'A'    angular (u2, u3) jittered-stratified over kappa strata within each bin, spatial iid;
          'SA'   both, with the spatial strata randomly permuted against the angular strata per (patch, bin).
    Returns float32 [4, n, NB * kappa]."""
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


def native_offsets(table_seed=86001):
    rs = np.random.default_rng(table_seed)
    return rs.random((4, 1, S.K), np.float32)


# ---------------------------------------------------------------------------------------------------------------- readout
QUAD = 4


def readout(E1, qpatch, frames_q, frames_p):
    """R(E1)(x_q, b'): [Q, NB, 3]. E1 [Npatch, NB, 3] incident table; qpatch [Q] receiver patch (-1: none -> 0);
    frames_q = (T, B, N) query frames [Q,3]; frames_p = (PT, PB, PN) patch frames of the carrier (world)."""
    Tq, Bq, Nq = frames_q
    PT, PB, PN = frames_p
    a = (np.arange(QUAD) + 0.5) / QUAD
    aa, bb = np.meshgrid(a, a, indexing='ij'); aa = aa.ravel(); bb = bb.ravel()
    bn = np.arange(NB)
    z = ((bn[:, None] // NPHI) + aa[None]) / NZ
    phi = ((bn[:, None] % NPHI) + bb[None]) * (2 * math.pi / NPHI) - math.pi
    r = np.sqrt(np.maximum(1 - z * z, 0))
    loc = np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)          # [NB, QQ, 3]
    out = np.zeros((len(qpatch), NB, 3))
    ok = qpatch >= 0
    qi = np.nonzero(ok)[0]
    p = qpatch[qi]
    for c0 in range(0, len(qi), 4096):
        sl = slice(c0, c0 + 4096)
        q_, p_ = qi[sl], p[sl]
        w = (loc[None, ..., 0:1] * Tq[q_][:, None, None] + loc[None, ..., 1:2] * Bq[q_][:, None, None]
             + loc[None, ..., 2:3] * Nq[q_][:, None, None])                 # [m, NB, QQ, 3]
        xp = np.einsum('mbqk,mk->mbq', w, PT[p_]); yp = np.einsum('mbqk,mk->mbq', w, PB[p_]); zp = np.einsum('mbqk,mk->mbq', w, PN[p_])
        iz = np.clip(np.floor(zp * NZ), 0, NZ - 1).astype(np.int64)
        ip = np.clip(np.floor((np.arctan2(yp, xp) + math.pi) * (NPHI / (2 * math.pi))), 0, NPHI - 1).astype(np.int64)
        bp = iz * NPHI + ip
        L = E1[p_[:, None, None], bp] / (ZBAR[bp] * DOMEGA)[..., None]
        L = L * (zp > 0)[..., None]
        out[q_] = (L * (z[None, ..., None] * (DOMEGA / (QUAD * QUAD)))).sum(2)
    return out
