"""Phase B scene configuration on top of the frozen Phase A fixture adapters (fixtures.py, unchanged).

Adds the material-group contract of the B2 operators: group_scale(patch, q) -> (group, RGB scale) at carrier surface
positions. Groups: one per Mitsuba BSDF (I1, I4) or per WL101 ER material index (I2, I3); the medium boundary is
group -1 (not a surface response), and so is a dielectric domain boundary. Textured diffuse albedo is the RGB scale (pi f at normal incidence and exit);
other groups have scale 1.
"""

import torch

import fixtures  # noqa: F401  (frozen Phase A adapters)
from fixtures import load  # noqa: F401
import mitsuba as mi
import drjit as dr

from coflo.physical.interop import index_torch, to_dr3, to_torch_rgb
from coflo.physical.tracing import dielectric_spec_index, medium_spec_index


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
    diel = dielectric_spec_index(fx)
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
        for domain in (medium, diel):
            if domain is not None:
                group = torch.where(surface == domain, torch.full_like(group, -1), group)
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


# ---------------------------------------------------------------------------------------------- material descriptors
def material_descriptors(fx):
    """{group: (family name, descriptor)} for fixtures whose groups are their surfaces (I4): each surface's Mitsuba BSDF
    read as a family descriptor. A bitmap reflectance gives its mean as the group descriptor; its texels are the
    per-point RGB scale of group_scale. Domain boundaries (medium, dielectric) are not surface groups and are skipped.
    Unsupported BSDF types raise."""
    import numpy as np
    out = {}
    domains = {medium_spec_index(fx), dielectric_spec_index(fx)}
    for g, spec in enumerate(fx.specs):
        if g in domains:
            continue
        shape = next(sh for sh in fx.scene.shapes() if sh.id() == spec.shape_id)
        bsdf = shape.bsdf()
        params = mi.traverse(bsdf)
        keys = set(params.keys())
        text = str(bsdf)
        if text.startswith("SmoothDiffuse"):
            if "reflectance.value" in keys:
                d = np.asarray(params["reflectance.value"], np.float64).reshape(3)
            else:
                d = np.asarray(params["reflectance.data"], np.float64).reshape(-1, 3).mean(0)
            out[g] = ("diffuse", d.tolist())
        elif text.startswith("RoughConductor") and "alpha.value" in keys:
            eta, k = float(np.asarray(params["eta.value"]).ravel()[0]), float(np.asarray(params["k.value"]).ravel()[0])
            if eta != 0.0 or k != 1.0:
                raise ValueError(f"surface {spec.shape_id}: conductor with Fresnel (eta {eta}, k {k}) is not in the family")
            a = float(np.asarray(params["alpha.value"]).ravel()[0])
            out[g] = ("rough_conductor", [a] + np.asarray(params["specular_reflectance.value"], np.float64).reshape(3).tolist())
        else:
            raise ValueError(f"surface {spec.shape_id}: no material family for {text.splitlines()[0]}")
    return out


def learned_operators(fx, carrier, group_scale, compilers, per_node, seed=0):
    """Group operators compiled from the learned family compilers: {group: K}, and the compiled states used.
    compilers: {family name: (Compiler, Family)}. The closure is uniform over a group; diffuse groups compile at the
    group descriptor and are divided by it (unit operator), so the per-point RGB scale restores the texel albedo."""
    import numpy as np
    from coflo.materials.er import ERResponse
    from coflo.physical.response_sampling import point_response
    from coflo.transport.operator import AngularCompiler
    reps = representatives(carrier, group_scale, per_group=1, seed=3)
    comp = AngularCompiler(carrier.nz, carrier.nphi, 7, 11)
    ops, states = {}, {}
    for g, (fam_name, d) in material_descriptors(fx).items():
        if g not in reps:
            continue
        compiler, fam = compilers[fam_name]
        st = compiler.states(fam, np.asarray([d]))
        states[g] = (fam_name, d, st[0].tolist())
        bind = (lambda st_: (lambda si, active: ERResponse(st_, arm=fam.arm)))(st[0])
        scale = list(d) if fam_name == "diffuse" else [1.0, 1.0, 1.0]
        p, q, _ = reps[g][0]
        ops[g] = comp.compile([point_response(fx, carrier, p, q, scale, bind=bind, seed=17 + g)], per_node, seed=seed + 7 * g)
    return ops, states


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


# ---------------------------------------------------------------------------------------------- I4 training configurations
AREA_EXCLUSION = 0.15     # training sphere / light positions keep this distance (world units) from every evaluated one


class AreaConfig(fixtures.AreaFixture):
    """The WL138 area-light fixture with an explicit light position and sphere centre (same construction as
    fixtures.AreaFixture, whose three views are the evaluated configurations)."""

    def __init__(self, light, sphere, resolution=256, tag=""):
        import math
        import numpy as np
        fixtures.add("ecro_use138")
        from opaque_views import C, MI, SC, TD, W, rgb
        self.C, self.TD, self.W, self.mi = C, TD, W, MI
        light, sphere = np.asarray(light, np.float64), [float(v) for v in sphere]
        cfg = {"lights": [C.FIX_LIGHT], "object": {"shape": "sphere", "kind": "opaque", "c": sphere}}
        d = TD.scene_dict(cfg, "V0", resolution, 1, 0, None)
        d["back"]["bsdf"]["reflectance"] = dict(type="bitmap", bitmap=MI.Bitmap(SC.texture("cchk").astype(np.float32)),
                                                filter_type="nearest", wrap_mode="clamp", raw=True)
        d["floor"]["bsdf"] = dict(type="roughconductor", material="none", distribution="ggx",
                                  alpha=.025, specular_reflectance=rgb([.82] * 3))
        half = (.38, .24)
        phi = 4 * math.pi ** 2 * C.R_LIGHT ** 2 * np.asarray(C.FIX_LIGHT["L"])
        T = MI.ScalarTransform4f
        normal = np.array([0., -math.cos(math.pi / 6), math.sin(math.pi / 6)])
        to_world = T.look_at(origin=light, target=light + normal, up=[0., 0., 1.])
        d["light0"] = dict(type="rectangle", to_world=to_world @ T.scale([*half, 1.]),
                           emitter=dict(type="area", radiance=rgb(phi / (math.pi * 4 * math.prod(half)))),
                           bsdf=dict(type="diffuse", reflectance=0.))
        self.view, self.resolution = tag, resolution
        self.scene = MI.load_dict(d)
        self.sensor = self.scene.sensors()[0]
        rects = ("floor", "back", "left", "right", "ceiling")
        self.specs = [fixtures.SurfaceSpec(k, "rect", fixtures.matrix(d[k]["to_world"]), fixtures.PATCH_SIZE) for k in rects]
        self.specs.append(fixtures.SurfaceSpec("object", "sphere", fixtures.sphere_matrix(d["object"]["center"],
                                                                                           d["object"]["radius"]),
                                               fixtures.PATCH_SIZE))
        self._pointers()
        self.identity = dict(fixture="I4", view=tag, light=list(map(float, light)), sphere=sphere,
                             half_extents=half, camera="V0")
        self.ctx = TD.Ctx(cfg, "V0", resolution)
        self.ctx.scene, self.ctx.sensor, self.ctx.has_obj = self.scene, self.sensor, False


def area_configs(split="train", seed=1394):
    """I4 training / validation configurations: rigid sphere positions x light positions, each at least
    AREA_EXCLUSION from the evaluated views' positions (baseline, light_moved, sphere_moved).
    train: 64 sphere centres x 4 light positions; val: 4 x 2. Sphere height and light height / orientation stay as
    in the evaluated views (the evaluated edits move them horizontally)."""
    import numpy as np
    fixtures.add("ecro_use138")
    from opaque_views import C
    origin = np.asarray(C.FIX_LIGHT["pos"], np.float64)
    lights_eval = [origin, origin + [-.65, 0., .28]]
    spheres_eval = [np.asarray(C.FIX_SPHERE_C, np.float64), np.asarray(C.FIX_SPHERE_C_MOVED, np.float64)]
    rng = np.random.default_rng([seed, ("train", "val").index(split)])
    n_s, n_l = (64, 4) if split == "train" else (4, 2)

    def draw(n, centre_y, xr, zr, avoid):
        out = []
        while len(out) < n:
            p = np.array([rng.uniform(*xr), centre_y, rng.uniform(*zr)])
            if min(np.linalg.norm(p - a) for a in avoid) >= AREA_EXCLUSION:
                out.append(p)
        return out

    spheres = draw(n_s, spheres_eval[0][1], (-1.0, 1.0), (-1.0, 0.6), spheres_eval)
    lights = draw(n_l, origin[1], (-1.0, 1.0), (-1.0, 0.0), lights_eval)
    return [dict(sphere=s.tolist(), light=l.tolist(), index=i * n_l + j) for i, s in enumerate(spheres)
            for j, l in enumerate(lights)]


# ---------------------------------------------------------------------------------------------- dielectric room (I5 / I6)
class DielectricRoom(fixtures.AreaFixture):
    """The WL130B S128 configuration (D01 room, smooth glass sphere r = 0.3, ior 1.5, spherical emitter r = 0.15, the
    recorded S128 camera) as a Mitsuba scene with surface carrier, for the shared functional framework. The sphere is a
    dielectric domain: adapter.dielectric names it for the physical tracer and the camera, and dielectric_domain()
    gives its WL130B domain geometry and pose. sphere / light override the recorded positions (rigid edits)."""

    def __init__(self, resolution=256, sphere=None, light=None, tag="S128"):
        import json
        import numpy as np
        fixtures.add("ecro_use138")
        from opaque_views import C, MI, TD, W
        self.C, self.TD, self.W, self.mi = C, TD, W, MI
        fx = json.loads((fixtures.ROOT / "experiments/coflo139/stage1.json").read_text(encoding="utf8"))["fixtures"]["S128"]
        cfg = json.loads(json.dumps(fx["configuration"]))
        if sphere is not None:
            cfg["object"]["c"] = [float(v) for v in sphere]
        if light is not None:
            cfg["lights"][0]["pos"] = [float(v) for v in light]
        d = TD.scene_dict(cfg, None, resolution, 1, 0, None)
        cam = fx["camera"]
        d["sensor"] = {"type": "perspective", "fov": cam["fov"],
                       "to_world": MI.ScalarTransform4f.look_at(origin=cam["o"], target=cam["t"], up=[0, 1, 0]),
                       "film": {"type": "hdrfilm", "width": resolution, "height": resolution, "rfilter": {"type": "box"},
                                "pixel_format": "rgb"}}
        self.view, self.resolution = tag, resolution
        self.scene = MI.load_dict(d)
        self.sensor = self.scene.sensors()[0]
        rects = ("floor", "back", "left", "right", "ceiling")
        self.specs = [fixtures.SurfaceSpec(k, "rect", fixtures.matrix(d[k]["to_world"]), fixtures.PATCH_SIZE) for k in rects]
        self.specs.append(fixtures.SurfaceSpec("object", "sphere", fixtures.sphere_matrix(d["object"]["center"],
                                                                                           d["object"]["radius"]),
                                               fixtures.PATCH_SIZE))
        self._pointers()
        self.sphere_center, self.sphere_radius = list(map(float, d["object"]["center"])), float(d["object"]["radius"])
        self.dielectric = {"shape_id": "object", "max_internal": 32}
        self.identity = dict(fixture="dielectric_room", view=tag, light=cfg["lights"][0]["pos"],
                             sphere=self.sphere_center, camera="S128")
        self.ctx = TD.Ctx(cfg, "V0", resolution)
        self.ctx.scene, self.ctx.sensor, self.ctx.has_obj = self.scene, self.sensor, False

    def dielectric_domain(self, device="cuda"):
        from coflo.geometry.convex import Domain, Rigid
        dom = Domain("SPH", [("ball", (0, 0, 0), self.sphere_radius)], faces=["sphere"], device=device)
        return dom, Rigid(None, self.sphere_center, device=device)


WL130B_CHECKPOINTS = {s: fixtures.ROOT / f"results/mch130/stageT/C2_SMOOTH_seed{s}.pt" for s in (13001, 13002)}
