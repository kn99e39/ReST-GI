"""Sample a surface response at a fixed surface point for operator compilation.

point_response(adapter, carrier, patch, q, scale, bind=None) returns a callable wi_local -> (wo_local, weight, valid)
in the carrier frame (t, b, n) at that point, light side. bind defaults to the adapter's physical response (oracle /
reference operators); learned responses pass their own bind(si, active). The weight is divided by the point's RGB
group scale, so textured groups compile to a unit operator.
"""

import drjit as dr
import mitsuba as mi
import torch

from .interop import bool_torch, rng, to_dr3, to_torch3, to_torch_rgb
from .tracing import facing, sided


def point_response(adapter, carrier, patch, q, scale, bind=None, seed=0):
    patch_t = torch.as_tensor([patch], device="cuda")
    q_t = torch.as_tensor([q], dtype=torch.float64, device="cuda")
    p, n, _ = carrier.rays(patch_t, torch.zeros(1, dtype=torch.long, device="cuda"), q_t)
    surface = carrier.patch_surface[patch_t]
    _, _, _, t, b, nn = carrier.locate(surface, p, patch=patch_t)
    frame = torch.stack((t[0], b[0], nn[0]))                     # rows: t, b, n
    scale_t = torch.as_tensor(scale, dtype=torch.float64, device="cuda").reshape(1, 3)
    bind = bind or adapter.bind
    calls = [0]

    def response(wi_local):
        N = len(wi_local)
        origin = (p + nn * 1e-3).expand(N, 3)
        ray = mi.Ray3f(to_dr3(origin, mi.Point3f), to_dr3((-nn).expand(N, 3)))
        si = adapter.scene.ray_intersect(ray)
        active = si.is_valid()
        if sided(adapter):
            si = facing(adapter, si, adapter.shape_index(si), ray.d)
        world = wi_local.to(torch.float64) @ frame
        wi = si.to_local(to_dr3(world))
        adapter.reseed(seed * 1000003 + calls[0])
        gen = rng(N, seed * 7919 + calls[0])
        calls[0] += 1
        r = bind(si, active)
        wo, _, weight, valid = r.sample(wi, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()),
                                        active & (wi.z > 1e-7), importance=True)
        wo_world = to_torch3(si.to_world(wo))
        return wo_world @ frame.T, to_torch_rgb(weight) / scale_t, bool_torch(valid & active)

    return response
