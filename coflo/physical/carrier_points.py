"""World points of the carrier's charts inside a Dr.Jit kernel: the way back from coflo.physical.carrier_address.

``SurfaceCarrier.rays`` maps (patch, u, v) to a world point and normal in torch, in double precision; a pass that starts
millions of rays on given patches spends more on that than on the rays. ``CarrierPoints`` is the same map for patches of
analytic surfaces (rectangle, box, sphere) as kernel operations in single precision. The area measure of these charts is
uniform (dA = patch area du dv). Patches of mesh surfaces are not held (``carrier_points`` then returns None).

An object belongs to its patches, not to a pose: what the charts are in the objects' own space is found once, and a call
turns it with the poses the carrier has then.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

FLAT, BALL = 12, 25                     # numbers a row: point, two edges, normal; ranges of (u, v), linear map and its normal map


def carrier_points(carrier, patches):
    """The CarrierPoints of the given patches (torch, long), or None when one of them is on a mesh surface."""
    kinds = [carrier.specs[s].kind for s in torch.unique(carrier.patch_surface[patches]).tolist()]
    return CarrierPoints(carrier, patches) if all(k in ("rect", "box", "sphere") for k in kinds) else None


class CarrierPoints:
    def __init__(self, carrier, patches):
        car, n, dt, dev = carrier, len(patches), torch.float64, patches.device
        self.carrier, self.surface, self._revision = car, car.patch_surface[patches], None
        ball = torch.tensor([s.kind == "sphere" for s in car.specs], device=dev)[self.surface]
        self.flat, self.round = torch.nonzero(~ball)[:, 0], torch.nonzero(ball)[:, 0]
        self.any_flat, self.any_ball = bool(len(self.flat)), bool(len(self.round))
        self.width = BALL if self.any_ball else FLAT
        face = car.patch_face[patches]
        of = lambda k: torch.tensor([f[k] for f in car._faces], device=dev)[face]
        nu, nv = of(5), of(6)
        local = patches - torch.tensor(car.face_base, device=dev)[face]
        self.cell = torch.stack(((local % nu) / nu.to(dt), 1 / nu.to(dt), torch.div(local, nu, rounding_mode="floor") / nv.to(dt), 1 / nv.to(dt)), 1)
        if self.any_flat:                               # corner, edges and normal of the patches in the object's space
            zero = torch.zeros(3, dtype=dt, device=dev)
            o, eu, ev = (torch.stack([zero if f[k] is None else f[k] for f in car._faces])[face[self.flat]] for k in (2, 3, 4))
            c = self.cell[self.flat]
            normal = torch.linalg.cross(eu, ev)
            back = torch.tensor([-1. if f in car._back else 1. for f in range(len(car._faces))], dtype=dt, device=dev)[face[self.flat]]
            self.rest = (o + c[:, :1] * eu + c[:, 2:3] * ev, c[:, 1:2] * eu, c[:, 3:4] * ev, normal * back[:, None])
        self.ball = mi.UInt32(mi.Int32(ball.to(torch.int32)))

    def _pose(self):
        car = self.carrier
        if self._revision == car.pose_revision:
            return
        m, inv = (torch.stack([p[k] for p in car._matrices])[self.surface] for k in (0, 1))
        rows = torch.zeros((len(self.surface), self.width), dtype=torch.float64, device=m.device)
        if self.any_flat:                               # the chart is affine
            f = self.flat
            o, eu, ev, normal = self.rest
            turn = lambda v: torch.einsum("nij,nj->ni", m[f, :3, :3], v)
            normal = torch.einsum("ni,nij->nj", normal, inv[f, :3, :3])
            rows[f, :12] = torch.cat((turn(o) + m[f, :3, 3], turn(eu), turn(ev), normal / torch.linalg.norm(normal, dim=1, keepdim=True)), 1)
        if self.any_ball:
            r = self.round
            rows[r] = torch.cat((self.cell[r], m[r, :3, :4].reshape(-1, 12), inv[r, :3, :3].mT.reshape(-1, 9)), 1)
        self.table = mi.Float(rows.to(torch.float32).reshape(-1).contiguous())
        self._revision = car.pose_revision

    def __call__(self, row, u, v):
        """row: index into the given patches (UInt32); u, v: chart coordinates. Returns (world point, world normal) at the
        carrier's current poses."""
        self._pose()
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
