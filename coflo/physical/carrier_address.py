"""The carrier's address of a surface point inside a Dr.Jit kernel.

``SurfaceCarrier.address`` (coflo.geometry.surfaces) maps (surface, world point, direction away from the surface) to
(patch, direction bin, q). A camera that reads a state at its hits has those points in its own kernel; taking them to
tensors and through the carrier's per-surface loops costs more than the read of the state itself. ``CarrierAddress``
is the same map for the analytic surfaces (rectangle, box, sphere) as kernel operations, so a hit leaves the kernel
with its address. Points on mesh surfaces are reported as not addressed: their charts stay with the carrier (``known``
is False there and the caller asks the carrier).

The tables hold the current poses and are made again when a pose of the carrier has changed.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

U = mi.UInt32
WS, WF = 21, 21                         # numbers per surface (inverse map 12, linear map 9) and per face
RECT, SPHERE, OTHER = 0, 1, 2


def carrier_address(carrier, double=False):
    """The CarrierAddress of a SurfaceCarrier (one per carrier and precision), or None for a carrier without analytic
    face tables."""
    if getattr(carrier, "_faces", None) is None or getattr(carrier, "_surface_faces", None) is None:
        return None
    kept = carrier.__dict__.setdefault("_address_kernel", {})
    if double not in kept:
        kept[double] = CarrierAddress(carrier, double)
    return kept[double]


class CarrierAddress:
    def __init__(self, carrier, double=False):
        """double: the arithmetic of the carrier (float64); the addresses then equal ``SurfaceCarrier.address`` to
        rounding of the last digits. Otherwise single precision, the precision of the hit points themselves: a
        point within about 1e-6 of a patch or bin edge (in units of the cell) may get the neighbouring cell, and q
        differs by about 1e-6 (up to 1e-3 in the azimuth of a direction next to the normal, where the azimuth carries
        no weight); double arithmetic inside a ray kernel costs several ms more a million points on a consumer GPU."""
        self.car, self._poses = carrier, None
        self.F = mi.Float64 if double else mi.Float

    def _tables(self):
        car, F = self.car, self.F
        poses = torch.stack([m[0] for m in car._matrices])
        if self._poses is not None and torch.equal(poses, self._poses):
            return
        unit = lambda v: v / torch.linalg.norm(v).clamp_min(1e-30)
        kinds, firsts, counts, twos, S = [], [], [], [], []
        for i, spec in enumerate(car.specs):
            faces = car._surface_faces[i]
            kinds.append({"rect": RECT, "box": RECT, "sphere": SPHERE}.get(spec.kind, OTHER))
            firsts.append(faces[0])
            counts.append(len(faces))
            twos.append(int(bool(spec.two_sided) and spec.kind == "rect"))
            m, inv = car._matrices[i]
            S += inv[:3, :4].reshape(-1).tolist() + m[:3, :3].reshape(-1).tolist()
        kinds.append(OTHER)                                 # one more row: indices past the carrier's surfaces
        firsts.append(0), counts.append(0), twos.append(0)
        S += [0.] * WS
        Fc, nu_, nv_, base = [], [], [], []
        for f, (i, kind, o, eu, ev, nu, nv) in enumerate(car._faces):
            row = [0.] * WF
            if kind == "rect":
                plain = unit(torch.linalg.cross(eu, ev))                            # the face's own normal
                t_obj, n_obj = car._face_frame(f, o[None])                          # the back side turns the normal
                tw, nw = car._vector_to_world(i, t_obj)[0], car._normal_to_world(i, n_obj)[0]
                row = (o.tolist() + eu.tolist() + ev.tolist() + [float(eu @ eu), float(ev @ ev)] + tw.tolist() + nw.tolist()
                       + plain.tolist() + [float(o @ plain)])
            Fc += row
            nu_.append(int(nu)), nv_.append(int(nv)), base.append(int(car.face_base[f]))
        self.S, self.Fc = F(S), F(Fc)
        self.kind, self.first, self.count, self.two = U(kinds), U(firsts), U(counts), U(twos)
        self.nu, self.nv, self.base = U(nu_), U(nv_), U(base)
        self.surfaces = len(car.specs)
        self._poses = poses

    def __call__(self, index, p, w, active):
        """index: carrier surface of each lane (UInt32), p: world points, w: directions away from the surface (any
        Mitsuba 3-vectors), active: the lanes to address. Returns (known, patch, bin, [u, v, zz, pp]): known marks the
        active lanes on analytic surfaces; patch and bin are UInt32, the four coordinates floats of the precision."""
        self._tables()
        car, F = self.car, self.F
        s = dr.minimum(U(index), self.surfaces)
        kind = dr.gather(U, self.kind, s, active)
        known = active & dr.neq(kind, OTHER)
        sphere = known & dr.eq(kind, SPHERE)
        gs = lambda k: dr.gather(F, self.S, s * WS + k, known)
        P, W = [F(p.x), F(p.y), F(p.z)], [F(w.x), F(w.y), F(w.z)]
        inv = [gs(k) for k in range(12)]
        q = [inv[4 * r] * P[0] + inv[4 * r + 1] * P[1] + inv[4 * r + 2] * P[2] + inv[4 * r + 3] for r in range(3)]
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        # the face: the nearest of a box's six, the side a two-sided rectangle is seen from, else the only one
        first, count = dr.gather(U, self.first, s, known), dr.gather(U, self.count, s, known)
        gf = lambda f, k, mask: dr.gather(F, self.Fc, f * WF + k, mask)
        face, best = U(first), dr.full(F, math.inf, dr.width(s))
        for k in range(6):
            valid = known & (count > 2) & (count > k)
            f = first + k
            distance = dr.abs(dot(q, [gf(f, 17 + c, valid) for c in range(3)]) - gf(f, 20, valid))
            better = valid & (distance < best)
            best, face = dr.select(better, distance, best), dr.select(better, f, face)
        two = known & dr.neq(dr.gather(U, self.two, s, known), 0)
        behind = two & (dot(W, [gf(first, 14 + c, two) for c in range(3)]) < 0)
        face = dr.select(behind, first + 1, face)
        flat = known & ~sphere
        g = lambda k: gf(face, k, flat)
        # (u, v) on the face
        d = [q[c] - g(c) for c in range(3)]
        u_r = dot(d, [g(3 + c) for c in range(3)]) / dr.select(flat, g(9), 1.)
        v_r = dot(d, [g(6 + c) for c in range(3)]) / dr.select(flat, g(10), 1.)
        length = dr.maximum(dr.sqrt(dot(q, q)), 1e-30)
        nq = [q[c] / length for c in range(3)]
        u_s = (dr.atan2(nq[2], nq[0]) + math.pi) / (2 * math.pi)
        v_s = (dr.clamp(nq[1], -1., 1.) + 1) / 2
        top = 1 - 1e-12
        u, v = dr.clamp(dr.select(sphere, u_s, u_r), 0., top), dr.clamp(dr.select(sphere, v_s, v_r), 0., top)
        nu, nv = dr.gather(U, self.nu, face, known), dr.gather(U, self.nv, face, known)
        iu, iv = dr.minimum(U(dr.floor(u * F(nu))), nu - 1), dr.minimum(U(dr.floor(v * F(nv))), nv - 1)
        patch = dr.gather(U, self.base, face, known) + iu + nu * iv
        up, vp = dr.clamp(u * F(nu) - F(iu), 0., 1.), dr.clamp(v * F(nv) - F(iv), 0., 1.)
        # the frame: constant on a flat face; on a sphere the azimuthal tangent and the radial normal
        M = [gs(12 + k) for k in range(9)]
        ts = [-nq[2], dr.zeros(F, dr.width(s)), nq[0]]
        pole = dr.sqrt(dot(ts, ts)) < 1e-9
        ts = [dr.select(pole, 1., ts[0]), dr.select(pole, 0., ts[1]), dr.select(pole, 0., ts[2])]
        tl = dr.maximum(dr.sqrt(dot(ts, ts)), 1e-30)
        ts = [c / tl for c in ts]
        t_s = [ts[0] * M[3 * r] + ts[1] * M[3 * r + 1] + ts[2] * M[3 * r + 2] for r in range(3)]
        n_s = [nq[0] * inv[c] + nq[1] * inv[4 + c] + nq[2] * inv[8 + c] for c in range(3)]
        nl = dr.maximum(dr.sqrt(dot(n_s, n_s)), 1e-30)
        n = [dr.select(sphere, n_s[c] / nl, g(14 + c)) for c in range(3)]
        t = [dr.select(sphere, t_s[c], g(11 + c)) for c in range(3)]
        along = dot(t, n)
        t = [t[c] - n[c] * along for c in range(3)]
        tl = dr.maximum(dr.sqrt(dot(t, t)), 1e-30)
        t = [c / tl for c in t]
        b = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]]
        # direction bin and the coordinates inside it (SurfaceCarrier.direction_coords)
        nz, nphi = car.nz, car.nphi
        z = dr.clamp(dot(W, n), 0., 1.)
        phf = (dr.atan2(dot(W, b), dot(W, t)) + math.pi) / (2 * math.pi)
        r = dr.clamp(dr.floor(z * nz), 0., nz - 1.)
        k = dr.clamp(dr.floor(phf * nphi), 0., nphi - 1.)
        z0, z1 = r / nz, (r + 1) / nz
        zz = dr.clamp((z * z - z0 * z0) / (z1 * z1 - z0 * z0), 0., 1.)
        pp = dr.clamp(phf * nphi - k, 0., 1.)
        return known, patch, U(r) * nphi + U(k), [up, vp, zz, pp]
