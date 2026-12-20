"""Phase B scene configuration on top of the frozen Phase A fixture adapters (fixtures.py, unchanged).

Adds the material-group contract of the B2 operators: group_scale(patch, q) -> (group, RGB scale) at carrier surface
positions. Groups: one per Mitsuba BSDF (I1, I4) or per WL101 ER material index (I2, I3); the medium boundary is
group -1 (not a surface response). Textured diffuse albedo is the RGB scale (pi f at normal incidence and exit);
other groups have scale 1.
"""

import torch

import fixtures  # noqa: F401  (frozen Phase A adapters)
from fixtures import load  # noqa: F401
import mitsuba as mi
import drjit as dr

from coflo.physical.interop import index_torch, to_dr3, to_torch_rgb
from coflo.physical.tracing import medium_spec_index


def _hits(fx, carrier, patch, q):
    p, n, _ = carrier.rays(patch, torch.zeros_like(patch), q)
    ray = mi.Ray3f(to_dr3(p + n * 1e-3, mi.Point3f), to_dr3(-n))
    return fx.scene.ray_intersect(ray)


def group_scale_fn(fx, carrier):
    specs = fx.specs
    diffuse = []
    for s, ptr in zip(specs, fx.ptrs):
        shape = next(sh for sh in fx.scene.shapes() if sh.id() == s.shape_id)
        diffuse.append(type(shape.bsdf()).__name__ == "BSDF" and str(shape.bsdf()).startswith("SmoothDiffuse"))
    medium = medium_spec_index(fx)
    tour = hasattr(fx, "ctx") and hasattr(fx.ctx, "PMATU")

    def group_scale(patch, q):
        si = _hits(fx, carrier, patch, q)
        surface = carrier.patch_surface[patch]
        scale = torch.ones(len(patch), 3, dtype=torch.float64, device="cuda")
        if tour:
            sid = fx.ctx.shape_id(si)
            pp, _ = fx.ctx.patch_bin(si, sid, si.n)
            group = index_torch(dr.gather(mi.UInt32, fx.ctx.PMATU, pp, si.is_valid()))
        else:
            group = surface.clone()
            ctx = mi.BSDFContext()
            s2 = mi.SurfaceInteraction3f(si)
            s2.wi = mi.Vector3f(0, 0, 1)
            value = to_torch_rgb(mi.Color3f(si.bsdf().eval(ctx, s2, mi.Vector3f(0, 0, 1), si.is_valid()))) * torch.pi
            for i, d in enumerate(diffuse):
                if d:
                    sel = surface == i
                    scale[sel] = value[sel]
        if medium is not None:
            group = torch.where(surface == medium, torch.full_like(group, -1), group)
        return group.long(), scale

    return group_scale


def representatives(carrier, group_scale, per_group=2, seed=0):
    """Up to per_group (patch, q, scale) surface points per group, from patch centres, spread over the carrier."""
    patch = torch.arange(carrier.NP, device="cuda")
    q = torch.full((carrier.NP, 4), .5, dtype=torch.float64, device="cuda")
    group, scale = group_scale(patch, q)
    reps = {}
    g = torch.Generator(device="cuda").manual_seed(seed)
    for gid in torch.unique(group).tolist():
        if gid < 0:
            continue
        idx = torch.nonzero(group == gid)[:, 0]
        idx = idx[torch.randperm(len(idx), generator=g, device="cuda")[:per_group]]
        reps[gid] = [(int(i), [.5, .5, .5, .5], scale[i].tolist()) for i in idx]
    return reps
