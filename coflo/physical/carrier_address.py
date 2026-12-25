"""The carrier's address of a surface point inside a Dr.Jit kernel.

``SurfaceCarrier.address`` (coflo.geometry.surfaces) maps (surface, world point, direction away from the surface) to
(patch, direction bin, q). A camera that reads a state at its hits has those points in its own kernel; taking them to
tensors and through the carrier's per-surface loops costs more than the read of the state itself. ``CarrierAddress``
is the same map for the analytic surfaces (rectangle, box, sphere) as kernel operations, so a hit leaves the kernel
with its address. Points on mesh surfaces are reported as not addressed: their charts stay with the carrier (``known``
is False there and the caller asks the carrier).

The tables hold the current poses and are made again when a pose of the carrier has changed.

Dr.Jit records every operation of a kernel in Python each time the kernel is built, and for a pass of up to about a
million points that recording, not the arithmetic, is what the address costs. So the kernel holds only the cases the
carrier has (no search of a box face without a box, no sphere without a sphere), and the frame of a flat face comes
from the table ready for use.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

U = mi.UInt32
WS, WF = 21, 24                         # numbers per surface (inverse map 12, linear map 9) and per face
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
                tw = unit(tw - nw * (tw @ nw))                                      # the frame as locate() leaves it
                row = (o.tolist() + eu.tolist() + ev.tolist() + [float(eu @ eu), float(ev @ ev)] + tw.tolist() + nw.tolist()
                       + plain.tolist() + [float(o @ plain)] + torch.linalg.cross(nw, tw).tolist())
            Fc += row
            nu_.append(int(nu)), nv_.append(int(nv)), base.append(int(car.face_base[f]))
        self.S, self.Fc = F(S), F(Fc)
        self.kind, self.first, self.count, self.two = U(kinds), U(firsts), U(counts), U(twos)
        self.nu, self.nv, self.base = U(nu_), U(nv_), U(base)
        self.surfaces = len(car.specs)
        self.any_box, self.any_two = max(counts) > 2, any(twos)
        self.any_sphere = SPHERE in kinds
        # the faces of an axis-aligned unit cube by (axis, side): the nearest face without a search over the six
        side, cube = [0] * (6 * len(kinds)), self.any_box
        for i, faces in enumerate(car._surface_faces):
            if len(faces) <= 2:
                continue
            seen = set()
            for f in faces:
                o, eu, ev = car._faces[f][2:5]
                plain = unit(torch.linalg.cross(eu, ev))
                axis = int(plain.abs().argmax())
                slot = 2 * axis + int(plain[axis] < 0)
                exact = abs(abs(float(plain[axis])) - 1) < 1e-9 and abs(float(o @ plain) - 1) < 1e-9
                cube = cube and exact and len(faces) == 6 and slot not in seen
                seen.add(slot)
                side[6 * i + slot] = f
        self.cube, self.side = cube, U(side)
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
        face = U(first)
        if self.any_box and self.cube:
            # the nearest face of the cube: the axis along which the point lies nearest to +-1, on the side of its sign
            box = known & (count > 2)
            gap = [dr.abs(dr.abs(q[c]) - 1) for c in range(3)]
            axis = dr.select(gap[1] < gap[0], U(1), U(0))
            low = dr.minimum(gap[0], gap[1])
            axis = dr.select(gap[2] < low, U(2), axis)
            along = dr.select(dr.eq(axis, 0), q[0], dr.select(dr.eq(axis, 1), q[1], q[2]))
            face = dr.select(box, dr.gather(U, self.side, s * 6 + axis * 2 + dr.select(along < 0, U(1), U(0)), box), face)
        elif self.any_box:
            best = dr.full(F, math.inf, dr.width(s))
            for k in range(6):
                valid = known & (count > 2) & (count > k)
                f = first + k
                distance = dr.abs(dot(q, [gf(f, 17 + c, valid) for c in range(3)]) - gf(f, 20, valid))
                better = valid & (distance < best)
                best, face = dr.select(better, distance, best), dr.select(better, f, face)
        if self.any_two:
            two = known & dr.neq(dr.gather(U, self.two, s, known), 0)
            behind = two & (dot(W, [gf(first, 14 + c, two) for c in range(3)]) < 0)
            face = dr.select(behind, first + 1, face)
        flat = known & ~sphere
        g = lambda k: gf(face, k, flat)
        # (u, v) on the face
        d = [q[c] - g(c) for c in range(3)]
        u = dot(d, [g(3 + c) for c in range(3)]) / dr.select(flat, g(9), 1.)
        v = dot(d, [g(6 + c) for c in range(3)]) / dr.select(flat, g(10), 1.)
        if self.any_sphere:
            length = dr.maximum(dr.sqrt(dot(q, q)), 1e-30)
            nq = [q[c] / length for c in range(3)]
            u = dr.select(sphere, (dr.atan2(nq[2], nq[0]) + math.pi) / (2 * math.pi), u)
            v = dr.select(sphere, (dr.clamp(nq[1], -1., 1.) + 1) / 2, v)
        top = 1 - 1e-12
        u, v = dr.clamp(u, 0., top), dr.clamp(v, 0., top)
        nu, nv = dr.gather(U, self.nu, face, known), dr.gather(U, self.nv, face, known)
        iu, iv = dr.minimum(U(dr.floor(u * F(nu))), nu - 1), dr.minimum(U(dr.floor(v * F(nv))), nv - 1)
        patch = dr.gather(U, self.base, face, known) + iu + nu * iv
        up, vp = dr.clamp(u * F(nu) - F(iu), 0., 1.), dr.clamp(v * F(nv) - F(iv), 0., 1.)
        # the frame: from the table on a flat face; on a sphere the azimuthal tangent and the radial normal
        t, n, b = ([g(k + c) for c in range(3)] for k in (11, 14, 21))
        if self.any_sphere:
            M = [dr.gather(F, self.S, s * WS + 12 + k, sphere) for k in range(9)]
            ts = [-nq[2], dr.zeros(F, dr.width(s)), nq[0]]
            pole = dr.sqrt(dot(ts, ts)) < 1e-9
            ts = [dr.select(pole, 1., ts[0]), dr.select(pole, 0., ts[1]), dr.select(pole, 0., ts[2])]
            tl = dr.maximum(dr.sqrt(dot(ts, ts)), 1e-30)
            ts = [c / tl for c in ts]
            t_s = [ts[0] * M[3 * r] + ts[1] * M[3 * r + 1] + ts[2] * M[3 * r + 2] for r in range(3)]
            n_s = [nq[0] * inv[c] + nq[1] * inv[4 + c] + nq[2] * inv[8 + c] for c in range(3)]
            nl = dr.maximum(dr.sqrt(dot(n_s, n_s)), 1e-30)
            n_s = [c / nl for c in n_s]
            along = dot(t_s, n_s)
            t_s = [t_s[c] - n_s[c] * along for c in range(3)]
            tl = dr.maximum(dr.sqrt(dot(t_s, t_s)), 1e-30)
            t_s = [c / tl for c in t_s]
            b_s = [n_s[1] * t_s[2] - n_s[2] * t_s[1], n_s[2] * t_s[0] - n_s[0] * t_s[2], n_s[0] * t_s[1] - n_s[1] * t_s[0]]
            t, n, b = ([dr.select(sphere, x[c], y[c]) for c in range(3)] for x, y in ((t_s, t), (n_s, n), (b_s, b)))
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
