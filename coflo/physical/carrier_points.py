"""World points of the carrier's charts inside a Dr.Jit kernel: the way back from coflo.physical.carrier_address.

``SurfaceCarrier.rays`` maps (patch, u, v) to a world point and normal in torch, in double precision; a pass that starts
millions of rays on given patches spends more on that than on the rays. ``CarrierPoints`` is the same map for patches of
analytic surfaces (rectangle, box, sphere) as kernel operations in single precision. The area measure of these charts is
uniform (dA = patch area du dv). Patches of mesh surfaces are not held (``carrier_points`` then returns None).
"""

import math

import drjit as dr
import mitsuba as mi
import torch

FLAT, BALL = 12, 25                     # numbers a row: point, two edges, normal; ranges of (u, v), linear map and its normal map


def carrier_points(carrier, patches):
    """The CarrierPoints of the given patches (torch, long) at the carrier's current poses, or None when one of them is on
    a mesh surface."""
    kinds = [carrier.specs[s].kind for s in torch.unique(carrier.patch_surface[patches]).tolist()]
    return CarrierPoints(carrier, patches) if all(k in ("rect", "box", "sphere") for k in kinds) else None


class CarrierPoints:
    def __init__(self, carrier, patches):
        car, n, dt = carrier, len(patches), torch.float64
        ball = torch.tensor([s.kind == "sphere" for s in car.specs], device=patches.device)[car.patch_surface[patches]]
        flat = torch.nonzero(~ball)[:, 0]
        self.any_flat, self.any_ball = bool(len(flat)), bool(ball.any())
        rows = torch.zeros((n, BALL if self.any_ball else FLAT), dtype=dt, device=patches.device)
        if self.any_flat:                               # the chart is affine: three corners of the patch give it
            at = lambda u, v: car.rays(patches[flat], torch.zeros_like(flat), torch.tensor([u, v, .5, .5], dtype=dt, device=patches.device).expand(len(flat), 4))
            o, nn, _ = at(0., 0.)
            rows[flat, :12] = torch.cat((o, at(1., 0.)[0] - o, at(0., 1.)[0] - o, nn), 1)
        if self.any_ball:
            on = torch.nonzero(ball)[:, 0]
            face = car.patch_face[patches[on]]
            for f in torch.unique(face).tolist():
                i, nu, nv = car._faces[f][0], car._faces[f][5], car._faces[f][6]
                r = on[face == f]
                local = patches[r] - car.face_base[f]
                m, inv = car._matrices[i]
                rows[r, :4] = torch.stack(((local % nu) / nu, torch.full_like(local, 1, dtype=dt) / nu, (local // nu) / nv,
                                           torch.full_like(local, 1, dtype=dt) / nv), 1).to(dt)
                rows[r, 4:16] = m[:3, :4].reshape(-1).to(dt)
                rows[r, 16:25] = inv[:3, :3].T.reshape(-1).to(dt)
        self.width = rows.shape[1]
        self.table = mi.Float(rows.to(torch.float32).reshape(-1).contiguous())
        self.ball = mi.UInt32(mi.Int32(ball.to(torch.int32)))

    def __call__(self, row, u, v):
        """row: index into the given patches (UInt32); u, v: chart coordinates. Returns (world point, world normal)."""
        g = lambda k: dr.gather(mi.Float, self.table, row * self.width + k)
        three = lambda k: mi.Vector3f(g(k), g(k + 1), g(k + 2))
        p, n = mi.Point3f(0.), mi.Vector3f(0, 0, 1)
        if self.any_flat:
            p, n = mi.Point3f(three(0) + u * three(3) + v * three(6)), three(9)
        if self.any_ball:
            s, c = dr.sincos((g(0) + u * g(1)) * (2 * math.pi) - math.pi)
            y = dr.clamp(2 * (g(2) + v * g(3)) - 1, -1., 1.)
            r = dr.safe_sqrt(1 - y * y)
            q = mi.Vector3f(r * c, y, r * s)
            row3 = lambda k: dr.dot(three(k), q)
            pb = mi.Point3f(row3(4) + g(7), row3(8) + g(11), row3(12) + g(15))
            nb = dr.normalize(mi.Vector3f(row3(16), row3(19), row3(22)))
            if not self.any_flat:
                return pb, nb
            ball = dr.neq(dr.gather(mi.UInt32, self.ball, row), 0)
            p, n = dr.select(ball, pb, p), dr.select(ball, nb, n)
        return p, n
