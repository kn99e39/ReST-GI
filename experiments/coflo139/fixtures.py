"""Original WL84, WL101 and WL138 fixture scenes bound to the canonical surface carrier.

Each adapter rebuilds the unchanged original scene, camera and lights from their historical sources and
exposes:
  scene, specs (coflo SurfaceSpec per transport surface), bind(si, active) -> physical response,
  medium (homogeneous index-matched medium domain or None), spots (spot lights not in the Mitsuba scene),
  rays(seed, spp) -> (ray, pixel), resolution, masks, reference_bands(spp, seed) -> [3, res, res, 3]
  (events n = 1, 2, >= 3 from the original physical renderer where one exists).
The physical responses are reference operators. They are not CoFLO learned responses.
"""

import math
from pathlib import Path
import sys

import numpy as np

from coflo.geometry.surfaces import SurfaceSpec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
PATCH_SIZE = 0.25          # world edge length of a carrier patch, shared by every fixture


def add(*names):
    for name in names:
        path = str(EXP / name)
        if path not in sys.path:
            sys.path.insert(0, path)


def matrix(transform):
    return tuple(tuple(float(x) for x in row) for row in np.asarray(transform.matrix, np.float64))


def sphere_matrix(center, radius):
    c, r = [float(x) for x in center], float(radius)
    return ((r, 0, 0, c[0]), (0, r, 0, c[1]), (0, 0, r, c[2]), (0, 0, 0, 1))


class Fixture:
    medium = None
    spots = ()
    reference_bands = None

    def reseed(self, value):
        """Per-pass seed of stochastic material plugins (no-op unless a fixture has one)."""

    def shape_index(self, si):
        """Spec index of each hit (len(specs) for shapes outside the carrier)."""
        import drjit as dr
        import mitsuba as mi
        index = mi.UInt32(len(self.specs))
        for i, ptr in enumerate(self.ptrs):
            if ptr is not None:
                index = dr.select(dr.eq(si.shape, ptr), mi.UInt32(i), index)
        return index

    def _pointers(self):
        import mitsuba as mi
        by_id = {s.id(): mi.ShapePtr(s) for s in self.scene.shapes()}
        self.ptrs = [by_id.get(s.shape_id) for s in self.specs]
        missing = [s.shape_id for s, p in zip(self.specs, self.ptrs) if p is None]
        if missing:
            raise ValueError(f"Carrier surfaces missing from scene: {missing}")


class MitsubaResponse:
    """Physical response of the scene's own Mitsuba BSDF in the local shading frame.

    Light-side (importance) use samples with the plugin in importance mode and evaluates f(w_light, w_out) cos with
    si.wi on the light side, which is the adjoint for the reciprocal BSDFs of the fixtures. The WL84 layered
    reference (lay81) is a stochastic estimator: eval is one random walk and sample returns the walk weight with a
    reported pdf of 1, so its eval / pdf is not a valid weight and only the plugin's own sample weight is used.
    """

    def __init__(self, si):
        import mitsuba as mi
        self.si = si
        self.bsdf = si.bsdf()
        self.mi = mi

    def sample(self, wi, u1, u2, active, importance=False):
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        bs, weight = self.bsdf.sample(mi.BSDFContext(mode), si, u1, u2, active)
        valid = active & (bs.pdf > 0) & (bs.wo.z > 1e-7)
        return bs.wo, bs.pdf, mi.Color3f(weight), valid

    def eval(self, wi, wo, active, importance=False):
        """f(wi, wo) cos(theta_o) in the local frame (wi on the light side for importance use)."""
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        return mi.Color3f(self.bsdf.eval(mi.BSDFContext(mode), si, wo, active))


class ClosureResponse:
    """Physical response of the original WL101 ER closure (WL83 runtime, unchanged)."""

    def __init__(self, closure):
        self.closure = closure

    def sample(self, wi, u1, u2, active, importance=False):
        import drjit as dr
        wo, pdf, weight, valid = self.closure.sample(wi, u1, u2, active)
        return wo, pdf, weight, valid & (wo.z > 1e-7) & dr.all(dr.isfinite(weight))

    def eval(self, wi, wo, active, importance=False):
        """f(wi, wo) cos(theta_o); the ER closure is reciprocal, so the mode does not matter."""
        return self.closure.eval(wi, wo, active)


# ---------------------------------------------------------------------------------------------- I4 area light
AREA_VIEWS = ("baseline", "light_moved", "sphere_moved")


class AreaFixture(Fixture):
    """WL138 area-light fixture exactly as results/coflo138/quick_edit_4096/render.py builds it."""

    def __init__(self, view="baseline", resolution=512):
        add("ecro_use138")
        from opaque_views import C, MI, SC, TD, W, rgb
        self.C, self.TD, self.W, self.mi = C, TD, W, MI
        origin = np.asarray(C.FIX_LIGHT["pos"])
        light = origin + [-.65, 0., .28] if view == "light_moved" else origin
        sphere = C.FIX_SPHERE_C_MOVED if view == "sphere_moved" else C.FIX_SPHERE_C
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
        self.view, self.resolution = view, resolution
        self.scene = MI.load_dict(d)
        self.sensor = self.scene.sensors()[0]
        rects = ("floor", "back", "left", "right", "ceiling")
        self.specs = [SurfaceSpec(k, "rect", matrix(d[k]["to_world"]), PATCH_SIZE) for k in rects]
        self.specs.append(SurfaceSpec("object", "sphere", sphere_matrix(d["object"]["center"], d["object"]["radius"]),
                                      PATCH_SIZE))
        self._pointers()
        self.identity = dict(fixture="I4", view=view, light=list(map(float, light)), sphere=list(map(float, sphere)),
                             half_extents=half, camera="V0")
        self.ctx = TD.Ctx(cfg, "V0", resolution)
        self.ctx.scene, self.ctx.sensor, self.ctx.has_obj = self.scene, self.sensor, False

    def bind(self, si, active):
        return MitsubaResponse(si)

    def pinhole(self):
        """(origin, fwd, right*sx, up*sy) fitted from the sensor: d ~ fwd + x right + y up, x = 2u - 1, y = 1 - 2v."""
        mi = self.mi
        d = lambda u, v: np.array(self.sensor.sample_ray(0., .5, mi.Point2f(u, v), mi.Point2f(.5))[0].d, np.float64).reshape(3)
        # sample_ray starts rays on the near-clip plane; the pinhole is the sensor's to_world translation
        o = np.array(self.sensor.world_transform().matrix, np.float64).reshape(4, 4)[:3, 3]
        f = d(.5, .5)
        r, u = d(1., .5), d(.5, 0.)
        return o, f, r / r.dot(f) - f, u / u.dot(f) - f

    def rays(self, seed, spp):
        mi, dr = self.mi, self.W.dr
        n = self.resolution ** 2
        idx = dr.arange(mi.UInt32, n * spp)
        pixel = idx // spp
        rng = self.TD.Rng(seed, n * spp)
        uv = mi.Point2f(mi.Float(pixel % self.resolution) + rng.next_1d(),
                        mi.Float(pixel // self.resolution) + rng.next_1d()) / self.resolution
        ray, _ = self.sensor.sample_ray(0., .5, uv, mi.Point2f(.5))
        return mi.Ray3f(ray), pixel


# ---------------------------------------------------------------------------------------------- I1 WL84 coated
WL84_CASES = ("test83_iid_1_L2", "test83_iid_0_L2", "test83_hard_1_L1")


class CoatFixture(Fixture):
    """WL84 coated-material scene with the original layered BSDF, light and camera (pose 0)."""

    def __init__(self, case="test83_iid_1_L2", resolution=512):
        add("fnto_compiled84", "fnto_compiled83")
        import render84 as ref
        import data83
        self.ref, self.mi, self.dr = ref, ref.mi, ref.dr
        ref.RR.RES = ref.R81.RES = resolution
        history = ROOT / "results/fnto_compiled81/results/data"
        materials = ROOT / "results/coflo138/wl84_wl101/primary/original_wl83_materials"
        tag, light, _ = ref.image_spec(case)
        population, index = tag.rsplit("_", 1)
        self.descriptor = data83.descs(str(materials), str(history), population)[int(index)]
        key = f"wl139_{tag}"
        ref.R81.REG[key] = self.descriptor
        d = ref.R81.scene_dict({"type": "lay81", "key": key}, light, 0)
        self.scene = self.mi.load_dict(d)
        self.resolution, self.case = resolution, case
        self.specs = [SurfaceSpec(k, "rect", matrix(d[k]["to_world"]), PATCH_SIZE) for k in ("floor", "wall")]
        self.specs += [SurfaceSpec("sphere", "sphere", matrix(d["sphere"]["to_world"]), PATCH_SIZE),
                       SurfaceSpec("cube", "box", matrix(d["cube"]["to_world"]), PATCH_SIZE)]
        self._pointers()
        self.identity = dict(fixture="I1", case=case, light=light, descriptor=list(map(float, self.descriptor)))

    def bind(self, si, active):
        return MitsubaResponse(si)

    def reseed(self, value):
        """lay81 draws its per-call random streams from a hash of the query and R81.PASS_SEED; the original
        renderers advance PASS_SEED every pass (render84 / existing_fixtures), so every pass here does too."""
        self.ref.R81.PASS_SEED["v"] = self.mi.UInt64(int(value) & 0xFFFFFFFFFFFF)
        self.dr.make_opaque(self.ref.R81.PASS_SEED["v"])

    def pinhole(self):
        o, fwd, right, up, s = self.ref._cam()
        return tuple(np.asarray(v, np.float64) for v in (o, fwd, np.asarray(right) * s, np.asarray(up) * s))

    def rays(self, seed, spp):
        ray, pixel = self.ref.rays_gpu(seed, spp)
        return ray, pixel


# ---------------------------------------------------------------------------------------------- I2 / I3 WL101
class TourFixture(Fixture):
    """WL101 Mirror Like ('near') or SSS Sphere ('sss') tour state, original ER materials and spot light."""

    def __init__(self, case="near", state=0, resolution=512):
        add("ecro_dyn101", "ecro86", "ecro_material100")
        import common100
        import pt100
        import scene86
        import seq101
        self.pt100, self.pt, self.mi, self.dr = pt100, pt100.PT, pt100.mi, pt100.dr
        workload = {"near": "V_NEAR_TOUR", "sss": "V_SSS_TOUR"}[case]
        _, states = seq101.tour_states(workload)
        geom, lights, sid, _ = next(row for row in states if row[2] == state)
        self.ctx = pt100.Ctx(geom, case)
        self.scene = self.ctx.scene
        self.light_list = lights
        self.lights = self.pt.Lights(lights)
        self.camera = dict(common100.P["datasets"][case]["camera"], res=resolution)
        self.case, self.state, self.resolution = case, state, resolution
        specs = []
        for r, (c, a1, a2, h1, h2, *_rest) in enumerate(scene86.stationary_rects()):
            specs.append(SurfaceSpec(f"r{r}", "rect", tuple(map(tuple, scene86.rect_matrix(np.asarray(c), np.asarray(a1),
                                                                                             np.asarray(a2), h1, h2))),
                                     PATCH_SIZE))
        for name, key in (("boxA", "A"), ("boxB", "B")):
            box = geom[key]
            ax = scene86.box_axes(box["yaw"])
            m = np.eye(4)
            for k in range(3):
                m[:3, k] = ax[k] * box["h"][k]
            m[:3, 3] = box["c"]
            specs.append(SurfaceSpec(name, "box", tuple(map(tuple, m)), PATCH_SIZE))
        fx = scene86.FX["sphere"]
        specs.append(SurfaceSpec("sph", "sphere", sphere_matrix(fx["center"], fx["radius"]), PATCH_SIZE))
        self.specs = specs
        self._pointers()
        pos, rgb, axis, cc = scene86.light_arrays(lights)
        self.spots = tuple(dict(pos=pos[i], rgb=rgb[i], axis=axis[i], cos_cutoff=float(cc[i])) for i in range(len(lights)))
        if case == "sss":
            albedo = [float(self.ctx.albedo[c][0]) for c in range(3)]
            self.medium = dict(shape_id="sph", center=list(map(float, fx["center"])), radius=float(fx["radius"]),
                               sigma=float(self.ctx.sigma), albedo=albedo, max_collisions=128)
        self.identity = dict(fixture="I3" if case == "sss" else "I2", workload=workload, state=state, geometry=geom,
                             lights=lights, camera=self.camera)

    def bind(self, si, active):
        dr, mi, pt = self.dr, self.mi, self.pt
        sid = self.ctx.shape_id(si)
        patch, _ = self.ctx.patch_bin(si, sid, si.to_world(si.wi))
        material = dr.gather(mi.UInt32, self.ctx.PMATU, patch, active)
        return ClosureResponse(pt.CD.DrClosure83("ER", self.ctx.mats.states, material))

    def pinhole(self):
        o, fwd, right, up, s = self.pt.cam_basis(self.camera)
        return tuple(np.asarray(v, np.float64) for v in (o, fwd, right * s, up * s))

    def rays(self, seed, spp):
        mi = self.mi
        rng = mi.PCG32(size=self.resolution ** 2 * spp, initstate=self.dr.opaque(mi.UInt64, seed))
        return self.pt.gen_rays(self.camera, self.resolution, spp, rng)

    def reference_bands(self, spp, seed, batch=8):
        z, timing = self.ctx.render(self.lights, "ER", self.camera, self.resolution, spp, seed, "cam", b=batch)
        pack = self.pt.pack(z, self.resolution, spp)
        return np.stack((pack["e1"], pack["e2"], pack["h"])), timing


def load(name, **kwargs):
    family, _, item = name.partition(":")
    if family == "area":
        return AreaFixture(item or "baseline", **kwargs)
    if family == "coat":
        return CoatFixture(item or WL84_CASES[0], **kwargs)
    if family in ("near", "sss"):
        return TourFixture(family, int(item or 0), **kwargs)
    raise ValueError(name)
