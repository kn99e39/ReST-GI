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


def representatives(carrier, group_scale, per_group=2, seed=0, search=64):
    """Up to per_group (patch, q, scale) surface points per group, from patch centres, spread over the carrier; a
    group seen at no patch centre is then searched among `search` random points per patch."""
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
    if search:
        # groups present on the carrier but at no patch centre (small material regions): search random points
        patch = patch.repeat_interleave(search)
        q = torch.rand(len(patch), 4, dtype=torch.float64, device="cuda", generator=g)
        group, scale = group_scale(patch, q)
        for gid in torch.unique(group).tolist():
            if gid < 0 or gid in reps:
                continue
            idx = torch.nonzero(group == gid)[:, 0]
            idx = idx[torch.randperm(len(idx), generator=g, device="cuda")[:per_group]]
            reps[gid] = [(int(patch[i]), q[i].tolist(), scale[i].tolist()) for i in idx]
    return reps


# ---------------------------------------------------------------------------------------------- training configurations
WL100_CONFIGS = fixtures.ROOT / "results/ecro_material100/configs.json"


def wl100_configs(case, split="train"):
    """WL100 configuration rows of the WL101 cases (near, sss): {'geom', 'lights': [lighting, ...], 'index'}.
    The WL101 tour states are the WL100 'test' rows; 'train' rows are disjoint from them by construction of WL100."""
    import json
    return json.loads(WL100_CONFIGS.read_text())[case][split]


class TourConfig(fixtures.TourFixture):
    """A WL101 case (near, sss) at an arbitrary geometry and lighting, built exactly as TourFixture builds a tour
    state (same materials, medium, room and light model). Used for generator training configurations."""

    def __init__(self, case, geom, lights, resolution=256, tag=None):
        fixtures.add("ecro_dyn101", "ecro86", "ecro_material100")
        import numpy as np
        import common100
        import pt100
        import scene86
        from coflo.geometry.surfaces import SurfaceSpec
        self.pt100, self.pt, self.mi, self.dr = pt100, pt100.PT, pt100.mi, pt100.dr
        self.ctx = pt100.Ctx(geom, case)
        self.scene = self.ctx.scene
        self.light_list = lights
        self.lights = self.pt.Lights(lights)
        self.camera = dict(common100.P["datasets"][case]["camera"], res=resolution)
        self.case, self.state, self.resolution = case, tag, resolution
        specs = []
        for r, (c, a1, a2, h1, h2, *_rest) in enumerate(scene86.stationary_rects()):
            specs.append(SurfaceSpec(f"r{r}", "rect", tuple(map(tuple, scene86.rect_matrix(np.asarray(c), np.asarray(a1),
                                                                                             np.asarray(a2), h1, h2))),
                                     fixtures.PATCH_SIZE))
        for name, key in (("boxA", "A"), ("boxB", "B")):
            box = geom[key]
            ax = scene86.box_axes(box["yaw"])
            m = np.eye(4)
            for k in range(3):
                m[:3, k] = ax[k] * box["h"][k]
            m[:3, 3] = box["c"]
            specs.append(SurfaceSpec(name, "box", tuple(map(tuple, m)), fixtures.PATCH_SIZE))
        fx = scene86.FX["sphere"]
        specs.append(SurfaceSpec("sph", "sphere", fixtures.sphere_matrix(fx["center"], fx["radius"]), fixtures.PATCH_SIZE))
        self.specs = specs
        self._pointers()
        pos, rgb, axis, cc = scene86.light_arrays(lights)
        self.spots = tuple(dict(pos=pos[i], rgb=rgb[i], axis=axis[i], cos_cutoff=float(cc[i])) for i in range(len(lights)))
        if case == "sss":
            albedo = [float(self.ctx.albedo[c][0]) for c in range(3)]
            self.medium = dict(shape_id="sph", center=list(map(float, fx["center"])), radius=float(fx["radius"]),
                               sigma=float(self.ctx.sigma), albedo=albedo, max_collisions=128)
        self.identity = dict(fixture="I3" if case == "sss" else "I2", config=tag, geometry=geom, lights=lights)
