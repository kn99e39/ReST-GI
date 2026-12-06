"""WL120 (OCQ v1) optical-correspondence engine for smooth, convex, homogeneous dielectric objects. Nothing shared is modified: the
WL119A / WL119B modules are imported unchanged (tracer_b sets the Mitsuba variant and the loop-record flag exactly as WL119B).

Correspondence (pullback) of an exit state.  An exit state is a point P on the object's outer surface and an outgoing direction W
(pointing away from the object, towards the reader).  Its radiance is a finite sum over optical branches
    L_out(P, W) = sum_b tau_b * L_ext(ray_b),      b = 0: external reflection R;  b = 1 + k: transmission with k internal reflections
where ray_b is the pre-image external ray (origin on the object, direction away from it: the external radiance arriving along -ray_b.d
is what the branch carries to (P, W)) and tau_b the product of unpolarised Fresnel factors (R: F; T R^k T: (1 - F_entry) * prod F_int
* (1 - F_exit); TIR gives F = 1; the eta^2 radiance factors of entry and exit cancel for air -> glass -> air).  Directions and Fresnel
factors use Mitsuba's own `fresnel` / `reflect` / `refract` in the hit's shading frame, i.e. the same interface response as the native
`dielectric` BSDF that the reference estimator samples.  The WL119B lens PLY carries no normals and Mitsuba computes vertex normals for
it (smooth shading; lens_b's 'flat-shaded' docstring is inaccurate: shading vs facet normal measured on LZ at mean 0.12 deg, max 0.46
deg); the correspondence uses the same shading frames as the reference estimator.

Two representations of the object-local transport (the material-local external reflection is always evaluated exactly at the query):
  exact   in-scene traversal of the object's own surface (`enumerate_branches`), branches R and T R^k T, k < KMAX;
  map     a compressed object-frame correspondence on a WL119B slot layout (object cell x ECRO bin x sub-bin): per slot and stored
          transmission branch the pre-image ray (origin, direction) and tau at the slot centre ('m0'), plus their central-difference
          derivatives with respect to the four slot coordinates ('m1', first order).  `CorrMap` builds and queries it.
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer_b as TB  # noqa: E402  (variant cuda_ad_rgb, loop-record flag as WL119B)
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
TWO_PI = 2 * math.pi
KMAX = 32            # internal reflections enumerated by the exact traversal (branches R, T R^0 T ... T R^31 T)
TAU_CUT = 1e-6       # an internal ray whose remaining throughput falls below this is truncated (counted in 'resid')
NB_MAP = {'sphere': 4, 'lens': 6}     # transmission branches stored per slot by the maps (T R^0 T ... T R^(n-1) T)


def ior_of(kind):
    assert kind in CB.SMOOTH_DIEL, f'OCQ v1 covers smooth dielectrics only (got {kind})'
    return float(CB.IOR[kind])


# ------------------------------------------------------------------------------------------------ exact traversal
def surface_hit(scene, obj, P, W, active=True):
    """Re-intersect the exit state: a ray from P + 2 mm * W along -W must hit the object within 1 mm of P from outside.  Returns the
    surface interaction and the validity mask (the WL119B table / probe validity rule)."""
    act = B_(active)
    si = scene.ray_intersect(mi.Ray3f(P + W * 2e-3, -W), act)
    ok = act & si.is_valid() & dr.eq(si.shape, obj) & (dr.norm(si.p - P) < 1e-3) & (si.wi.z > 1e-6)
    return si, ok


def enumerate_branches(scene, obj, ior, P, W, kmax=KMAX, active=True):
    """Exact branch enumeration of exit states (P, W).  Returns a dict:
      ok      Bool   the exit state is valid (surface_hit)
      org[b]  Point3f, dir[b] Vector3f   pre-image external ray of branch b (b = 0 R, b = 1 + k T R^k T), already offset off the surface
      pt[b]   Point3f  the branch's exit point on the surface (no offset)
      tau[b]  Float  branch throughput (0 where the branch does not exist, e.g. TIR exit, or the lane is invalid)
      tir[b]  Bool   the branch's internal path contains a total internal reflection
      resid   Float  throughput still inside after kmax internal reflections (truncated)
      lost    Float  throughput of internal rays that failed to hit the object again (numerical leaks; 0 for a closed surface)
      nint    UInt32 interior hits evaluated (diagnostic)"""
    si0, ok = surface_hit(scene, obj, P, W, active)
    eta = float(ior)
    F0, cos_t0, eta_it0, eta_ti0 = mi.fresnel(si0.wi.z, eta)
    out = {'ok': ok, 'org': [], 'dir': [], 'tau': [], 'tir': [], 'pt': []}
    wr = si0.to_world(mi.reflect(si0.wi))
    rr = si0.spawn_ray(wr)
    out['org'].append(rr.o); out['dir'].append(rr.d); out['tau'].append(dr.select(ok, F0, 0.0)); out['tir'].append(B_(False))
    out['pt'].append(si0.p)
    wt = si0.to_world(mi.refract(si0.wi, cos_t0, eta_ti0))
    ray = si0.spawn_ray(wt)
    tau_in = dr.select(ok, 1.0 - F0, 0.0)
    act = ok & (tau_in > TAU_CUT)
    nl = dr.width(tau_in)
    tir_any = dr.zeros(B_, nl); lost = dr.zeros(F, nl); nint = dr.zeros(U, nl); trunc = dr.select(ok & ~act, tau_in, 0.0)
    dr.eval(ray, tau_in, act)
    for k in range(kmax):
        si = scene.ray_intersect(ray, act)
        hit = act & si.is_valid() & dr.eq(si.shape, obj) & (si.wi.z < 0)
        lost = lost + dr.select(act & ~hit, tau_in, 0.0)
        Fk, cos_t, eta_it, eta_ti = mi.fresnel(si.wi.z, eta)
        tir = hit & (Fk >= 1.0)
        wo = si.to_world(mi.refract(si.wi, cos_t, eta_ti))
        ro = si.spawn_ray(wo)
        tau_out = dr.select(hit, tau_in * (1.0 - Fk), 0.0)
        out['org'].append(ro.o); out['dir'].append(ro.d); out['tau'].append(tau_out); out['tir'].append(tir_any); out['pt'].append(si.p)
        tir_any = tir_any | tir
        wrf = si.to_world(mi.reflect(si.wi))
        ray = si.spawn_ray(wrf)
        tau_in = dr.select(hit, tau_in * Fk, 0.0)
        nint = nint + dr.select(hit, U(1), U(0))
        act = hit & (tau_in > TAU_CUT)
        trunc = trunc + dr.select(hit & ~act, tau_in, 0.0)
        dr.schedule(ray, tau_in, act, tir_any, lost, nint, trunc, *out['org'][-1:], *out['dir'][-1:], out['tau'][-1])
        dr.eval()
        if not dr.any(act):
            # pad the remaining branches with zero throughput (fixed branch count and lane width for every call)
            for _ in range(k + 1, kmax):
                out['org'].append(ro.o); out['dir'].append(ro.d); out['tau'].append(dr.zeros(F, nl)); out['tir'].append(dr.zeros(B_, nl))
                out['pt'].append(si.p)
            break
    out['resid'] = trunc + dr.select(act, tau_in, 0.0)
    out['lost'] = lost; out['nint'] = nint
    return out


def choose_branch(taus, u):
    """Choose one branch per lane with probability tau_b / sum(tau) from a uniform u; returns (index UInt32, total throughput)."""
    tot = F(0.0)
    for t in taus:
        tot = tot + t
    acc = F(0.0); idx = U(len(taus) - 1); chosen = B_(False)
    x = u * tot
    for b, t in enumerate(taus):
        acc = acc + t
        pick = ~chosen & (x < acc) & (t > 0)
        idx = dr.select(pick, U(b), idx); chosen = chosen | pick
    # lanes whose u * tot reached the end through rounding: last branch with tau > 0
    last = U(0)
    for b, t in enumerate(taus):
        last = dr.select(t > 0, U(b), last)
    idx = dr.select(chosen, idx, last)
    return idx, tot


def select_by_index(arrs, idx, typ):
    """arrs[b] (list of Dr.Jit arrays of one type) -> per-lane arrs[idx]."""
    res = arrs[0]
    for b in range(1, len(arrs)):
        res = dr.select(dr.eq(idx, b), arrs[b], res)
    return res


# ------------------------------------------------------------------------------------------------ slot coordinates (canonical pose)
class SlotGeo:
    """Slot layout of the object at its canonical pose (object frame): WL119B cell grids (sphere (8l) x (4l) lat-long, lens L72 x l^2)
    with the WL119B patch-centre frames, ECRO bins (4 rings uniform in cos theta x 16 sectors) and k x k sub-bins (m = k^2).  Slot
    coordinates: (a, b) in [0, 1)^2 inside the cell (the cell's own surface parameters, as tracer_b._cell_point), (z, p) in [0, 1)^2
    inside the sub-bin (ring and sector fractions).  `ctx` is a tracer_b.Ctx of a configuration with the object at the canonical pose."""

    def __init__(self, ctx, level, m):
        self.ctx = ctx; self.level = int(level); self.m = int(m); self.k = int(round(math.sqrt(m)))
        assert self.k * self.k == self.m
        if ctx.obj_sphere:
            self.ncell = C.SPH_NPHI * C.SPH_NZ * self.level * self.level
        else:
            self.ncell = LB.n_patches(self.level)
        self.nslot = self.ncell * C.NB * self.m

    def cell_and_frac(self, p, surf=None):
        """Cell index and in-cell fractions (a, b) of points p on the object (canonical pose)."""
        ctx = self.ctx; lev = self.level
        if ctx.obj_sphere:
            snp, snz = C.SPH_NPHI * lev, C.SPH_NZ * lev
            q = (p - ctx.SC) * (1.0 / C.R_SPH)
            zz = (q.y + 1.0) * 0.5 * snz; pp = (dr.atan2(q.z, q.x) + math.pi) * (snp / TWO_PI)
            iz = dr.clamp(dr.floor(zz), 0, snz - 1); ip = dr.clamp(dr.floor(pp), 0, snp - 1)
            return U(ip) + U(snp) * U(iz), dr.clamp(pp - ip, 0.0, 1.0), dr.clamp(zz - iz, 0.0, 1.0)
        nr, ns, nrim, nb = LB.grid(lev)
        q = p - ctx.LCv
        ph = dr.atan2(q.z, q.x)
        top = dr.eq(surf, 0); rim = dr.eq(surf, 2)
        cc = dr.select(top, ctx.CTOP, ctx.CBOT)
        cos_t = dr.clamp(dr.select(top, 1.0, -1.0) * (p.y - cc.y) / LB.R_CURV, -1.0, 1.0)
        u = (1.0 - cos_t) / (1.0 - LB.COS_TMAX)
        a_cap = dr.clamp(u * nr, 0, nr - 1e-4); b_cap = dr.clamp((ph + math.pi) * (ns / TWO_PI), 0, ns - 1e-4)
        a_rim = dr.clamp((q.y / LB.EDGE + 0.5) * nb, 0, nb - 1e-4); b_rim = dr.clamp((ph + math.pi) * (nrim / TWO_PI), 0, nrim - 1e-4)
        a = dr.select(rim, a_rim, a_cap); b = dr.select(rim, b_rim, b_cap)
        i1 = dr.floor(a); i2 = dr.floor(b)
        ncap = nr * ns
        cell = dr.select(rim, U(2 * ncap) + U(i1) * nrim + U(i2), U(surf) * ncap + U(i1) * ns + U(i2))
        return cell, a - i1, b - i2

    def dir_slot(self, cell, w):
        """Sub-bin index (bin * m + sub) and in-sub-bin fractions (z, p) of world directions w in the cell's patch-centre frame
        (directions below the frame's horizon clamp into ring 0, as WL119B _lookup)."""
        t, bv, n = self.ctx._cell_frame(cell, self.level)
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
        k = self.k
        zc = dr.clamp(z, 0.0, 1.0 - 1e-7) * (C.NZ * k)
        pc = (dr.atan2(y, x) + math.pi) * (C.NPHI * k / TWO_PI)
        zb = dr.clamp(dr.floor(zc), 0, C.NZ * k - 1); pb = dr.clamp(dr.floor(pc), 0, C.NPHI * k - 1)
        bn = (U(zb) // k) * C.NPHI + (U(pb) // k); sb = (U(zb) % k) * k + (U(pb) % k)
        return bn * self.m + sb, dr.clamp(zc - zb, 0.0, 1.0), dr.clamp(pc - pb, 0.0, 1.0)

    def slot_state(self, slot, a, b, z, p):
        """Exit state (point, true normal, direction, face) at slot `slot` and slot coordinates (a, b, z, p)."""
        ctx = self.ctx; k = self.k
        cell = slot // (C.NB * self.m); rem = slot % (C.NB * self.m); bn = rem // self.m; sb = rem % self.m
        pnt, nn, fr = ctx._cell_point(cell, self.level, a, b)
        zb = F(bn // C.NPHI) * k + F(sb // k); pb = F(bn % C.NPHI) * k + F(sb % k)
        zz = (zb + z) / (C.NZ * k); ph = (pb + p) * (TWO_PI / (C.NPHI * k)) - math.pi
        r = dr.safe_sqrt(1.0 - zz * zz)
        t, bv, nf = fr
        w = t * (r * dr.cos(ph)) + bv * (r * dr.sin(ph)) + nf * zz
        if ctx.obj_sphere:
            surf = U(0)
        else:
            nr, ns, nrim, nb = LB.grid(self.level)
            ncap = nr * ns
            surf = dr.select(cell >= 2 * ncap, U(2), cell // ncap)
        return pnt, nn, w, surf


class CorrMap:
    """Compressed object-frame correspondence on a slot layout (level, m): for every slot and stored transmission branch j (T R^j T,
    j < nbr) the pre-image ray origin o (3), direction d (3) and tau (1) at the slot centre, and (order 1) their derivatives with respect
    to the slot coordinates (a, b, z, p) by central differences with step h (in slot units).  Built at the canonical pose (object
    frame); queries at another rigid pose are transformed into that frame (`to_obj`, `from_obj`).  Slots whose centre state is invalid
    (outer side / observer test) store tau = 0 and their derivatives are zeroed when a difference stencil point's state is invalid (state
    validity only: a branch absent at a node enters with its tau = 0, see __init__)."""

    def __init__(self, ctx, ior, level, m, order=1, nbr=None, h=0.25, kmax=KMAX):
        t0 = time.perf_counter()
        self.geo = SlotGeo(ctx, level, m); self.order = order; self.h = h
        self.nbr = nbr or NB_MAP['sphere' if ctx.obj_sphere else 'lens']
        ns = self.geo.nslot; nb = self.nbr
        stencil = [(0, 0, 0, 0)]
        if order >= 1:
            for d in range(4):
                for s in (+1, -1):
                    e = [0, 0, 0, 0]; e[d] = s; stencil.append(tuple(e))
        vals = np.zeros((len(stencil), ns, nb, 7), np.float32); okst = np.zeros((len(stencil), ns), bool)
        chunk = 1 << 20
        for si_, st in enumerate(stencil):
            for c0 in range(0, ns, chunk):
                n = min(chunk, ns - c0)
                slot = dr.arange(U, n) + c0
                co = [F(0.5 + h * st[d]) for d in range(4)]
                pnt, nn, w, surf = self.geo.slot_state(slot, *co)
                ok_in = dr.dot(w, nn) > 1e-3
                br = enumerate_branches(ctx.scene, ctx.obj, ior, pnt, w, kmax=kmax, active=ok_in)
                arr = []
                for j in range(nb):
                    o, d_, t = br['org'][1 + j], br['dir'][1 + j], br['tau'][1 + j]
                    arr += [o.x, o.y, o.z, d_.x, d_.y, d_.z, t]
                dr.eval(*arr, br['ok']); dr.sync_thread()
                a = np.stack([np.asarray(x, np.float32) for x in arr], 1).reshape(n, nb, 7)
                vals[si_, c0:c0 + n] = a
                okst[si_, c0:c0 + n] = np.asarray(br['ok'], bool)
                del br, arr
        base = vals[0]
        base[~okst[0]] = 0.0
        self.V0 = base                                      # [ns, nb, 7]
        if order >= 1:
            # central differences over the stencil nodes whose exit states are valid (the declared design: where the branch
            # topology changes inside a slot, e.g. at a TIR onset, the linearisation error is measured (m1 vs ocq_x, m0 controls),
            # not repaired; at a TIR node tau = 0 is the physical limit and the stored ray continues the grazing refraction)
            D = np.zeros((ns, nb, 7, 4), np.float32)
            for d in range(4):
                vp, vm = vals[1 + 2 * d], vals[2 + 2 * d]
                good = okst[1 + 2 * d] & okst[2 + 2 * d] & okst[0]
                D[good, :, :, d] = (vp[good] - vm[good]) / (2 * h)
            self.D = D
        self.build_s = time.perf_counter() - t0
        self.nbytes = int(self.V0.nbytes + (self.D.nbytes if order >= 1 else 0))
        self.valid_frac = float(okst[0].mean())
        self._dv = None

    @classmethod
    def load(cls, ctx, path):
        """A map saved by `save` (canonical-pose ctx of the same object)."""
        z = np.load(path)
        self = cls.__new__(cls)
        self.geo = SlotGeo(ctx, int(z['level']), int(z['m'])); self.order = int(z['order']); self.h = float(z['h'])
        self.nbr = int(z['nbr']); self.V0 = np.asarray(z['V0']); self.D = np.asarray(z['D']) if self.order >= 1 else None
        self.build_s = float(z['build_s']); self.nbytes = int(z['nbytes']); self.valid_frac = float(z['valid_frac'])
        self._dv = None
        return self

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        path = Path(path); tmp = path.parent / f'.{path.name}.tmp{os.getpid()}.npz'
        np.savez(tmp, V0=self.V0, D=self.D if self.order >= 1 else np.zeros(0, np.float32), level=self.geo.level, m=self.geo.m,
                 order=self.order, h=self.h, nbr=self.nbr, build_s=self.build_s, nbytes=self.nbytes, valid_frac=self.valid_frac)
        os.replace(tmp, path)

    def device(self):
        if self._dv is None:
            self._dv = (F(np.ascontiguousarray(self.V0).ravel()),
                        F(np.ascontiguousarray(self.D).ravel()) if self.order >= 1 else None)
        return self._dv

    def query(self, P, W, surf, to_obj=None, from_obj=None):
        """Pre-image rays of the stored transmission branches for exit states (P, W) (world frame; P on the object surface; surf = lens
        face for lenses).  to_obj / from_obj: rigid transforms (callables on (points, vectors)) between the pose and the canonical
        pose.  Returns lists org[j], dir[j], tau[j] (world frame), j < nbr."""
        Pc, Wc = (P, W) if to_obj is None else to_obj(P, W)
        cell, a, b = self.geo.cell_and_frac(Pc, surf)
        sub, z, p = self.geo.dir_slot(cell, Wc)
        slot = cell * (C.NB * self.geo.m) + sub
        V, D = self.device()
        nb = self.nbr
        dl = [a - 0.5, b - 0.5, z - 0.5, p - 0.5]
        orgs, dirs, taus = [], [], []
        for j in range(nb):
            g = lambda q: dr.gather(F, V, (slot * nb + j) * 7 + q)
            vals = [g(q) for q in range(7)]
            if self.order >= 1:
                for q in range(7):
                    for d in range(4):
                        vals[q] = vals[q] + dl[d] * dr.gather(F, D, ((slot * nb + j) * 7 + q) * 4 + d)
            o = mi.Point3f(vals[0], vals[1], vals[2]); d_ = dr.normalize(mi.Vector3f(vals[3], vals[4], vals[5]))
            t = dr.maximum(vals[6], 0.0)
            if from_obj is not None:
                o, d_ = from_obj(o, d_)
            orgs.append(o); dirs.append(d_); taus.append(t)
        return orgs, dirs, taus


# ------------------------------------------------------------------------------------------------ rigid transforms
def rigid(c_from, c_to, rot_deg=0.0, axis=(0.0, 0.0, 1.0)):
    """(to_obj, from_obj) for a pose that equals the canonical pose rotated by rot_deg about `axis` through the object centre and
    translated from centre c_from (canonical) to c_to (pose): x_pose = R (x_can - c_from) + c_to."""
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    th = math.radians(rot_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    cf = [float(v) for v in c_from]; ct = [float(v) for v in c_to]

    def mul(M, v):
        return mi.Vector3f(M[0, 0] * v.x + M[0, 1] * v.y + M[0, 2] * v.z, M[1, 0] * v.x + M[1, 1] * v.y + M[1, 2] * v.z,
                           M[2, 0] * v.x + M[2, 1] * v.y + M[2, 2] * v.z)
    RT = R.T

    def to_obj(P, W):
        q = mul(RT, mi.Vector3f(P.x - ct[0], P.y - ct[1], P.z - ct[2]))
        return mi.Point3f(q.x + cf[0], q.y + cf[1], q.z + cf[2]), mul(RT, W)

    def from_obj(P, W):
        q = mul(R, mi.Vector3f(P.x - cf[0], P.y - cf[1], P.z - cf[2]))
        return mi.Point3f(q.x + ct[0], q.y + ct[1], q.z + ct[2]), mul(R, W)
    return to_obj, from_obj, R
