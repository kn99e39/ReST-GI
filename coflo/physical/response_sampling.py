"""Sample a surface response at a fixed surface point for operator compilation.

point_response(adapter, carrier, patch, q, scale, bind=None) returns a callable wi_local -> (wo_local, weight, valid)
in the carrier frame (t, b, n) at that point, light side. bind defaults to the adapter's physical response (oracle /
reference operators); learned responses pass their own bind(si, active). The weight is divided by the point's RGB
group scale, so textured groups compile to a unit operator.

When the bound response can give the density of a drawn direction and its value at a pair of directions
(``sample_density`` and ``eval_pdf``, as coflo.physical.mesh_scene.BsdfResponse does), the returned object also has
``sample`` and ``evaluate``, the interface of the lattice technique of coflo.transport.operator.AngularCompiler.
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

    def hit(wi_local):
        N = len(wi_local)
        origin = (p + nn * 1e-3).expand(N, 3)
        ray = mi.Ray3f(to_dr3(origin, mi.Point3f), to_dr3((-nn).expand(N, 3)))
        si = adapter.scene.ray_intersect(ray)
        active = si.is_valid()
        if sided(adapter):
            si = facing(adapter, si, adapter.shape_index(si), ray.d)
        world = wi_local.to(torch.float64) @ frame
        return si, active, si.to_local(to_dr3(world))

    def draw(wi_local, density):
        si, active, wi = hit(wi_local)
        adapter.reseed(seed * 1000003 + calls[0])
        gen = rng(len(wi_local), seed * 7919 + calls[0])
        calls[0] += 1
        r = bind(si, active)
        sample = r.sample_density if density else r.sample
        wo, pdf, weight, valid = sample(wi, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()),
                                        active & (wi.z > 1e-7), importance=True)
        wo_world = to_torch3(si.to_world(wo))
        out = (wo_world @ frame.T, to_torch_rgb(weight) / scale_t, bool_torch(valid & active))
        return out + (pdf.torch().to(torch.float64),) if density else out

    def response(wi_local):
        return draw(wi_local, False)

    probe = bind(*hit(torch.tensor([[0., 0., 1.]], dtype=torch.float64, device="cuda"))[:2])
    if not (hasattr(probe, "sample_density") and hasattr(probe, "eval_pdf")):
        return response

    def evaluate(wi_local, wo_local):
        """(f cos(wo) / scale [N, 3], density of drawing wo per solid angle [N]) at pairs of local directions."""
        si, active, wi = hit(wi_local)
        wo = si.to_local(to_dr3(wo_local.to(torch.float64) @ frame))
        ok = active & (wi.z > 1e-7) & (wo.z > 1e-7)
        value, pdf = bind(si, active).eval_pdf(wi, wo, ok, importance=True)
        keep = bool_torch(ok)
        value = torch.where(keep[:, None], to_torch_rgb(value), torch.zeros((len(keep), 3), dtype=torch.float64, device="cuda"))
        return value / scale_t, torch.where(keep, pdf.torch().to(torch.float64), torch.zeros(len(keep), dtype=torch.float64, device="cuda"))

    response.sample = lambda wi_local: draw(wi_local, True)
    response.evaluate = evaluate
    return response


def lobe_half_angles(adapter, carrier, samples=8192, seed=0):
    """Per carrier surface [len(specs)], radians: the half-angle of the cone about the mean reflected direction that
    holds half of the reflected flux, for light arriving 45 degrees off the normal, measured by sampling the surface's
    physical response at the centre of its largest patch. 0 for an ideal mirror, about 45 degrees for a diffuse
    surface, near twice the roughness (in radians) for a GGX lobe. Domain boundaries (medium, dielectric) and surfaces
    whose probe gives no valid sample get infinity."""
    return _probe_lobes(adapter, carrier, samples, seed)[0]


CONE = 22.5                     # degrees, half-angle: where _probe_lobes looks for the part of a response that is not diffuse


def _probe_lobes(adapter, carrier, samples, seed):
    """(lobe_half_angles, coats) from one probe a surface. coats: the share of the reflected flux that lies within CONE of the mirror direction beyond what
    a cosine lobe sends there; 0 for a diffuse surface, 0.2 for a car paint (a coat of 4 % reflectance on a strong diffuse base, whose half-angle is that of
    the base), near 1 for a mirror."""
    import math
    from .tracing import dielectric_specs, medium_spec_index
    dev = carrier.device
    out = torch.full((len(adapter.specs),), math.inf, dtype=torch.float64, device=dev)
    coats, even = torch.zeros_like(out), math.cos(math.pi / 4) * math.sin(math.radians(CONE)) ** 2
    ahead = torch.tensor([-math.sin(math.pi / 4), 0., math.cos(math.pi / 4)], dtype=torch.float64, device=dev)
    domains = {medium_spec_index(adapter), *dielectric_specs(adapter)}
    wi = torch.tensor([math.sin(math.pi / 4), 0., math.cos(math.pi / 4)], dtype=torch.float64, device=dev).expand(samples, 3)
    for s in range(len(adapter.specs)):
        if s in domains:
            continue
        patches = torch.nonzero(carrier.patch_surface == s)[:, 0]
        patch = int(patches[torch.argmax(carrier.patch_area[patches])])
        wo, weight, valid = point_response(adapter, carrier, patch, [.5, .5, .5, .5], [1., 1., 1.], seed=seed + s)(wi)
        w = torch.where(valid, weight.sum(-1), torch.zeros_like(weight[:, 0])).clamp_min(0)
        if float(w.sum()) <= 0:
            continue
        coats[s] = (float(w[(wo @ ahead) > math.cos(math.radians(CONE))].sum() / w.sum()) - even) / (1 - even)
        mean = (wo * w[:, None]).sum(0)
        mean = mean / mean.norm().clamp_min(1e-30)
        angle = torch.acos((wo @ mean).clamp(-1, 1))
        order = torch.argsort(angle)
        share = torch.cumsum(w[order], 0) / w.sum()
        out[s] = angle[order][torch.searchsorted(share, torch.tensor(.5, dtype=share.dtype, device=dev)).clamp_max(samples - 1)]
    return out, coats


def scene_lobes(adapter, carrier):
    """lobe_half_angles of an adapter's scene, measured once per adapter and carrier layout and kept on the adapter
    (the responses of a loaded scene do not change with its poses). Callers that change a material drop
    ``adapter._lobes``."""
    return _kept_lobes(adapter, carrier)[1]


def scene_coats(adapter, carrier):
    """The share of each surface's reflected flux that is not diffuse (_probe_lobes), measured and kept with scene_lobes."""
    return _kept_lobes(adapter, carrier)[2]


def _kept_lobes(adapter, carrier):
    key = (len(adapter.specs), int(carrier.NP), str(carrier.device))
    kept = getattr(adapter, "_lobes", None)
    if kept is None or kept[0] != key:
        kept = adapter._lobes = (key, *_probe_lobes(adapter, carrier, 8192, 0))
    return kept
