"""Scenes of the playground: the WL139 fixture families that have trained Phase C components, and the cushion room.

  near   WL101 Mirror Like room   (boxes A and B, the sphere and the point light move)   generator + group operators
  sss    WL101 SSS Sphere room    (boxes A and B, the sphere and the point light move)   + medium scatter kernel
  area   WL138 area-light room    (opaque sphere and the area light move)         generator + group operators
  glass  WL130A A_SPH glass room  (glass sphere and the sphere light move)        generator + group operators
                                                                                  + WL130B boundary net
  cushion  WL141A cushion room    (LR3 cushion mesh and the cube move)            compiled Lambert operator only: no
                                                                                  generator was trained for this room

A scene owns the coflo scene adapter (built by the unchanged experiment adapters in experiments/coflo139) and its
SurfaceCarrier, and applies a configuration {object id: {"pos": [x, y, z], "yaw": rad}} in one of two ways:

  inplace   the Mitsuba scene is edited in place (pt86.Ctx.set_geom for the WL101 rooms, scene parameters for the
            WL138 and cushion rooms) and the carrier is moved by SurfaceCarrier.set_pose; no new scene is created
  rebuild   a new adapter and carrier are built for every configuration, as WL139 Phase D does. Dr.Jit's OptiX
            compile fails after about 300 scene builds in one process (WL139 worklog), so this mode has a budget.

Learned components are loaded from a directory holding <family>_operators.pt and <family>_generator.pt (default:
results/coflo139/phase_c; for glass results/coflo_playground/glass, written by coflo_playground/train_glass.py). The
sss medium kernel is the WL139A v2 atom kernel (default: results/coflo139a/atom_v2/atom_kernel.pt, the canonical
medium since WL139D); the WL139 address-level kernel sss_kernel.pt is used only when given explicitly. Nothing here
trains or changes them.
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import camera as CAM
from . import rules

ROOT = Path(__file__).resolve().parents[1]
EXP139 = ROOT / "experiments" / "coflo139"
CHECKPOINTS = ROOT / "results" / "coflo139" / "phase_c"
MEDIUM_KERNEL = ROOT / "results" / "coflo139a" / "atom_v2" / "atom_kernel.pt"     # canonical sss medium (WL139D)
GLASS_CHECKPOINTS = ROOT / "results" / "coflo_playground" / "glass"
SCENES = ("near", "sss", "area", "glass", "cushion")
PARTITIONS = ("grid", "atlas")
SCENE_BUILD_BUDGET = 300        # about where Dr.Jit's OptiX compile starts to fail in one process (WL139 worklog)


def experiment_modules():
    """The WL139 scene adapters (experiments/coflo139/fixtures.py, scenes_b.py), imported unchanged."""
    for p in (str(ROOT), str(EXP139)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import mitsuba as mi
    if mi.variant() != "cuda_ad_rgb":
        mi.set_variant("cuda_ad_rgb")
    import fixtures
    import scenes_b
    return fixtures, scenes_b


def cushion_modules():
    """The WL141 fixture library and the rooms of WL141A (experiments/coflo141, coflo141a), imported unchanged."""
    needed = [ROOT / "experiments" / "coflo141", ROOT / "experiments" / "coflo141a", ROOT / "coflo" / "geometry" / "atlas.py"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        raise RuntimeError("the cushion scene needs the WL141 / WL141A mesh carrier (branch Canonical_CoFLO); "
                           "not in this checkout: " + ", ".join(missing))
    for p in (ROOT, *needed[:2]):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import mitsuba as mi
    if mi.variant() != "cuda_ad_rgb":
        mi.set_variant("cuda_ad_rgb")
    import run_room
    import scene141
    return scene141, run_room


def lambert_components():
    """Components of the cushion room: the compiled Lambert response of WL141 (all its surfaces are diffuse) and no
    generator. `explicit_orders` = k: the state holds b_2 .. b_k, each order from the one before it, read at the
    second hit (path orders n <= k + 1 in the image; the first-hit build holds b_(k+1) as well, for the same n)."""
    from coflo.transport import operator
    if hasattr(operator, "DiffuseResponse"):    # the response with its value: the operator has no sampling pattern
        response = operator.DiffuseResponse(seed=1)
    else:                                       # branches before WL146: drawn directions alone
        import torch
        S, _ = cushion_modules()
        torch.manual_seed(1)                    # lambert() draws from the global stream
        torch.cuda.manual_seed_all(1)
        response = S.lambert
    ops = {0: operator.AngularCompiler(4, 16, 7, 11).compile([response], 512, seed=1)}
    return dict(operators=ops, generator=None, frame=None, kernel=None, explicit_orders=CushionScene.DEPTH - 1,
                files=dict(operators="compiled Lambert response", generator="none"))


def load_components(family, directory=None, generator=True, medium_kernel=None):
    """Frozen learned components of a family: group operators, Global generator (with its training frame), and the
    medium kernel of sss (medium_kernel: a kernel file; default MEDIUM_KERNEL). Returns a dict; files are read only."""
    import torch
    if family == "cushion":
        return lambert_components()
    from coflo.training import global_training as GT
    directory = Path(directory or (GLASS_CHECKPOINTS if family == "glass" else CHECKPOINTS))
    files = {}
    path = directory / f"{family}_operators.pt"
    d = torch.load(path, map_location="cpu", weights_only=False)
    files["operators"] = str(path)
    out = dict(operators={g: K.cuda() for g, K in d["operators"].items()}, generator=None, frame=None, kernel=None)
    if generator:
        path = directory / f"{family}_generator.pt"
        out["generator"], meta = GT.load(path)
        out["frame"] = meta.get("frame")
        out["generator_meta"] = {k: v for k, v in meta.items() if isinstance(v, (int, float, str, list, tuple))}
        files["generator"] = str(path)
    if family == "sss":
        from coflo.training import medium_training as MT
        path = Path(medium_kernel or MEDIUM_KERNEL)
        out["kernel"], _ = MT.load(path)
        files["medium_kernel"] = str(path)
    if family == "glass":
        from coflo.materials.dielectric import load_boundary_net
        _, scenes_b = experiment_modules()
        path = scenes_b.WL130B_CHECKPOINTS[GlassScene.BOUNDARY_SEED]
        out["boundary_net"] = load_boundary_net(path, device="cuda")
        files["boundary_net"] = str(path)
    out["files"] = files
    return out


def _plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))


def _range(rows):
    a = np.asarray(rows, np.float64)
    return a.min(0).tolist(), a.max(0).tolist()


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 3)


class Scene:
    family = None
    up = "z"
    reconstruct = False                 # readout of the state: assembled (canonical); True adds the mesh edge reconstruction
    pole_join = False                   # True joins the state at the poles of analytic spheres (readout.assemble_values)
    readout = "first"                   # where the camera reads the state: at the "first" hit (the default readout
                                        # of CoFLO, TransportCamera.trace_first) or at the "second" (trace)

    def __init__(self, resolution, edit_mode):
        if edit_mode not in ("inplace", "rebuild"):
            raise ValueError(edit_mode)
        self.resolution, self.edit_mode = int(resolution), edit_mode
        self.scene_builds = 0
        self.fallback = None            # why in-place editing was given up, if it was
        self.fx = self.car = None

    def _new_carrier(self):
        from coflo.geometry.surfaces import SurfaceCarrier
        self.car = SurfaceCarrier(self.fx.specs, device="cuda")

    def apply(self, config):
        """Makes `config` the current configuration. Returns {stage: ms}."""
        t = {}
        if self.edit_mode == "inplace":
            t0 = time.perf_counter()
            try:
                self._apply_inplace(config)
                t["scene_update_inplace"] = _ms(t0)
            except Exception as e:      # an untested Mitsuba parameter path must not end the session
                self.fallback = f"{type(e).__name__}: {e}"
                self.edit_mode = "rebuild"
                print(f"[playground] in-place edit failed ({self.fallback}); using rebuild from now on", flush=True)
        if self.edit_mode == "rebuild":
            t0 = time.perf_counter()
            self._rebuild(config)
            t["scene_rebuild"] = _ms(t0)
            t0 = time.perf_counter()
            self._new_carrier()
            t["carrier"] = _ms(t0)
        self._config = _plain(config)
        return t

    def settle(self):
        """Takes every movable part a step away and back through the in-place edit. Mitsuba keeps a shape that was
        edited in another form than one that never was, and the kernels differ with it: without this the first builds
        and frames after the first edit of each object compile their kernels again (0.2 to 0.4 s)."""
        away = copy.deepcopy(self._config)
        for part in away.values():
            part["pos"][0] += 1e-3
        for config in (away, copy.deepcopy(self._config)):
            if self.edit_mode == "inplace":
                self.apply(config)
        return self

    def _list_emitters(self):
        """The scene's emitting surfaces at their current poses, for the link relation, in which they block
        (coflo.transport.link_coupling.scene_coupling)."""
        import mitsuba as mi
        from coflo.physical.mesh_scene import emitter_specs
        self.fx.emitters = emitter_specs(self.fx.scene, mi)

    def _follow(self, sphere, light):
        """After an in-place edit of a room with one sphere ("object") and one light: the fixture's surface list and
        the carrier at the sphere's new centre, and the light."""
        from coflo.geometry.surfaces import SurfaceSpec
        i = self.car.index["object"]
        m = self.fixtures.sphere_matrix(sphere, self.radius)
        specs = list(self.fx.specs)
        specs[i] = SurfaceSpec("object", "sphere", m, specs[i].patch_size)
        self.car.set_pose("object", m)
        self.fx.specs = specs
        self.car.specs = tuple(specs)
        self.fx.sphere_center = sphere
        self.fx.identity = dict(self.fx.identity, light=light, sphere=sphere, view="playground")
        self._list_emitters()

    def config(self):
        return copy.deepcopy(self._config)

    def default_config(self):
        return copy.deepcopy(self._default)

    def transport_camera(self, view, spp, seed, batch, readout="first", **options):
        """The camera pass of one frame; view: the viewport camera (camera.PinholeRays). readout: where the state will
        be read (see ``readout`` above). options: further arguments of TransportCamera (medium_through, chains)."""
        from coflo.rendering.transport_camera import TransportCamera
        return TransportCamera(self.fx, self.car, spp, seed, batch=batch, **options)

    def set_resolution(self, resolution):
        self.resolution = int(resolution)
        self.fx.resolution = self.resolution

    def group_scale(self):
        """(patch, q) -> (operator group, RGB scale) of the current scene."""
        return self.scenes_b.group_scale_fn(self.fx, self.car)

    def hit_material(self):
        """group_scale() at a surface interaction of the camera: (si, surface index, active) -> (group mi.Int32,
        scale mi.Color3f), the values scenes_b.group_scale_fn gives at the address of the hit (TransportCamera's
        ``material``). None where group_scale() needs no lookup of the point."""
        import drjit as dr
        import mitsuba as mi
        from coflo.physical.tracing import dielectric_spec_index, medium_spec_index
        fx = self.fx
        shapes = {sh.id(): sh for sh in fx.scene.shapes()}
        diffuse = [type(shapes[s.shape_id].bsdf()).__name__ == "BSDF" and str(shapes[s.shape_id].bsdf()).startswith("SmoothDiffuse")
                   for s in fx.specs]
        flags = mi.UInt32([int(d) for d in diffuse] + [0])                  # one more: indices past the specs
        domains = [d for d in (medium_spec_index(fx), dielectric_spec_index(fx)) if d is not None]
        tour = hasattr(fx, "ctx") and hasattr(fx.ctx, "PMATU")

        def at(si, index, active):
            if tour:
                found = getattr(fx, "hit_patch", None)          # the response of this hit has looked the patch up
                if found is not None and found[0].index == si.p.x.index:
                    pp = found[1]
                else:
                    pp, _ = fx.ctx.patch_bin(si, fx.ctx.shape_id(si), si.n)
                group = mi.Int32(dr.gather(mi.UInt32, fx.ctx.PMATU, pp, active))
                scale = mi.Color3f(1.)
            else:
                group = mi.Int32(index)
                s2 = mi.SurfaceInteraction3f(si)
                s2.wi = mi.Vector3f(0, 0, 1)
                value = mi.Color3f(si.bsdf().eval(mi.BSDFContext(), s2, mi.Vector3f(0, 0, 1), active)) * dr.pi
                plain = dr.neq(dr.gather(mi.UInt32, flags, dr.minimum(index, len(diffuse)), active), 0)
                scale = dr.select(plain, value, mi.Color3f(1.))
            for d in domains:
                group = dr.select(dr.eq(index, d), mi.Int32(-1), group)
            return group, scale

        return at

    def medium_parts(self):
        """(spec index, world-to-object matrix) of the medium boundary (experiments/coflo139/phase_c.medium_parts)."""
        from coflo.physical.tracing import medium_spec_index
        spec = medium_spec_index(self.fx)
        return spec, np.linalg.inv(np.asarray(self.fx.specs[spec].to_world, np.float64))


# ------------------------------------------------------------------------------------------- WL101 rooms (near, sss)
_SPHERE_HOME = {}


class TourScene(Scene):
    """WL101 Mirror Like ('near') or SSS Sphere ('sss') room, starting at tour state 0 (Phase D near:0 / sss:0)."""
    up = "z"

    def __init__(self, case, resolution, edit_mode="inplace"):
        super().__init__(resolution, edit_mode)
        self.family = self.case = case
        # the sss sphere's pole faces the camera and its state is smooth there: the nodes of that pole are read
        # joined (measured in coflo.transport.readout; the area-light room's sphere is the case against a default)
        self.pole_join = case == "sss"
        self.fixtures, self.scenes_b = experiment_modules()
        self.fixtures.add("ecro_dyn101", "ecro86", "ecro_material100")
        import scene86
        self.S = scene86
        # the authored centre, kept apart from the value _place_sphere writes: a second scene of this process starts
        # from it, not from wherever the first one left the sphere
        home = _SPHERE_HOME.setdefault("center", [float(v) for v in scene86.FX["sphere"]["center"]])
        self._place_sphere(home)
        self.fx = self.fixtures.TourFixture(case, 0, self.resolution)
        self._lobe_response()
        self.scene_builds = 1
        self._geom = _plain(self.fx.identity["geometry"])
        self._lights = _plain(self.fx.light_list)
        self.radius = float(scene86.FX["sphere"]["radius"])
        self._sphere0 = [float(v) for v in scene86.FX["sphere"]["center"]]      # the only position of every training scene
        self._sphere = list(self._sphere0)
        self._default = self._to_config(self._geom, self._lights, self._sphere)
        self._config = copy.deepcopy(self._default)
        self._new_carrier()
        names = [s.shape_id for s in self.fx.specs]
        self.spec_object = {names.index("boxA"): 0, names.index("boxB"): 1, names.index("sph"): 2}
        self._camera = dict(origin=list(self.fx.camera["origin"]), target=list(self.fx.camera["target"]),
                            fov_deg=float(self.fx.camera["fov_deg"]))

    lobe_closure = True

    def _lobe_response(self):
        """The fixture's response through coflo.physical.lobe_closure: the same closure, recorded only as far as the
        materials of the room use it. The patch of a hit is looked up once, for the response and for
        hit_material(). lobe_closure = False keeps the fixture's own response."""
        if not self.lobe_closure:
            return
        import drjit as dr
        import mitsuba as mi
        from coflo.physical.lobe_closure import LobeMaterials
        fx = self.fx
        made = {}

        def bind(si, active):
            table = fx.ctx.PMATU
            if made.get("of") is not table:                     # the materials in use, again when the table changes
                made["of"], made["materials"] = table, LobeMaterials(fx.ctx.mats.states, used=np.asarray(table))
            pp, _ = fx.ctx.patch_bin(si, fx.ctx.shape_id(si), si.n)
            fx.hit_patch = (si.p.x, pp)
            return made["materials"].bind(dr.gather(mi.UInt32, table, pp, active), active)

        fx.bind = bind

    def group_scale(self):
        """The groups of scenes_b.group_scale_fn, looked up at the surface's own point. That function finds the point
        with a short ray, which meets the other surface where two touch: under a box or the sphere that stands on the
        floor. What the backend makes once per scene (backend_coflo._surfaces) must not hold where the objects stood."""
        import drjit as dr
        import mitsuba as mi
        import torch
        from pt86 import SHAPE_NAMES
        from coflo.physical.cuda_kernel import upload
        from coflo.physical.interop import array, index_torch, to_dr3
        from coflo.physical.tracing import medium_spec_index
        fx, car = self.fx, self.car
        shape = [SHAPE_NAMES.index(s.shape_id) for s in fx.specs]
        medium = medium_spec_index(fx)

        def group_scale(patch, q):
            surface = car.patch_surface[patch]
            p, n, _ = car.rays(patch, torch.zeros_like(patch), q)
            si = dr.zeros(mi.SurfaceInteraction3f, len(patch))
            si.p, si.n = to_dr3(p, mi.Point3f), to_dr3(n, mi.Normal3f)
            found, _ = fx.ctx.patch_bin(si, mi.UInt32(array(mi.Int32, upload(shape, torch.int32)[surface])), si.n)
            group = index_torch(dr.gather(mi.UInt32, fx.ctx.PMATU, found))
            if medium is not None:
                group = torch.where(surface == medium, torch.full_like(group, -1), group)
            return group, torch.ones((len(patch), 3), dtype=torch.float64, device=car.device)

        return group_scale

    @staticmethod
    def _to_config(geom, lights, sphere):
        c = {f"box{k}": dict(pos=list(geom[k]["c"]), yaw=float(geom[k]["yaw"])) for k in "AB"}
        c["sphere"] = dict(pos=list(sphere), yaw=0.0)
        for i, l in enumerate(lights):
            c[f"light{i}"] = dict(pos=list(l["pos"]), yaw=0.0)
        return c

    def _to_scene(self, config):
        geom, lights = copy.deepcopy(self._geom), copy.deepcopy(self._lights)
        for k in "AB":
            geom[k]["c"] = [float(v) for v in config[f"box{k}"]["pos"]]
            geom[k]["yaw"] = float(config[f"box{k}"].get("yaw", geom[k]["yaw"]))
        for i, l in enumerate(lights):
            l["pos"] = [float(v) for v in config[f"light{i}"]["pos"]]
        sphere = [float(v) for v in config["sphere"]["pos"]] if "sphere" in config else list(self._sphere)
        if len(sphere) != 3:
            raise ValueError("the sphere position needs three numbers")
        return geom, lights, sphere

    def default_camera(self):
        return dict(self._camera)

    def trained_ranges(self):
        """Per object: range of the generator's training configurations (WL100 train split), or None if unreadable."""
        try:
            rows = json.loads(self.scenes_b.WL100_CONFIGS.read_text())[self.case]["train"]
        except Exception:
            return {}
        out = {}
        for k in "AB":
            lo, hi = _range([r["geom"][k]["c"] for r in rows])
            ylo, yhi = _range([[r["geom"][k]["yaw"]] for r in rows])
            out[f"box{k}"] = dict(min=lo, max=hi, yaw=[ylo[0], yhi[0]])
        lo, hi = _range([l[0]["pos"] for r in rows for l in r["lights"]])
        out["light0"] = dict(min=lo, max=hi)
        out["sphere"] = dict(min=list(self._sphere0), max=list(self._sphere0))     # it never moved in training
        return out

    def describe(self):
        tr = self.trained_ranges()
        objects = []
        for k in "AB":
            h = [float(v) for v in self._geom[k]["h"]]
            objects.append(dict(id=f"box{k}", label=f"box {k}", kind="box", half=h, yaw=True,
                                bounds=dict(min=[-2.0, -2.0, h[2]], max=[2.0, 2.0, 3.0 - h[2]]), trained=tr.get(f"box{k}")))
        r = self.radius
        objects.append(dict(id="sphere", label="sphere", kind="sphere", radius=r, yaw=False,
                            bounds=dict(min=[-2.0 + r, -2.0 + r, r], max=[2.0 - r, 2.0 - r, 3.0 - r]),
                            trained=tr.get("sphere")))
        for i in range(len(self._lights)):
            objects.append(dict(id=f"light{i}", label="point light" if i == 0 else f"point light {i}", kind="light",
                                yaw=False, bounds=dict(min=[-1.95, -1.95, 0.05], max=[1.95, 1.95, 2.95]),
                                trained=tr.get(f"light{i}")))
        title = {"near": "WL101 Mirror Like room (near)", "sss": "WL101 SSS Sphere room (sss)"}[self.case]
        return dict(name=self.case, title=title, up="z", objects=objects, backend="coflo",
                    static=[], room=dict(min=[-2.0, -2.0, 0.0], max=[2.0, 2.0, 3.0]),
                    notes=["Poses are checked geometrically (inside the room, no intersections); the generator's "
                           "training range is narrower and is shown per object.",
                           "The sphere stood at one position in every training scene: any other position is outside "
                           "the generator's training range.",
                           "The first edit of a kind in a session compiles kernels once (0.2 to 0.7 s, state and frame together); later edits do not."])

    def validate(self, config):
        try:
            geom, lights, sphere = self._to_scene(config)
        except (KeyError, TypeError, ValueError) as e:
            return False, f"malformed configuration: {e}"
        return rules.check_room(geom, lights, dict(center=sphere, radius=self.radius), self.S.FX["panel"])

    def _box_matrix(self, box):
        ax = self.S.box_axes(box["yaw"])
        m = np.eye(4)
        for k in range(3):
            m[:3, k] = ax[k] * box["h"][k]
        m[:3, 3] = box["c"]
        return tuple(map(tuple, m))

    def _place_sphere(self, sphere):
        """The sphere centre the experiment code reads when it builds a scene or its geometry tables
        (scene86.FX['sphere'], a value of this process only)."""
        self.S.FX["sphere"]["center"] = [float(v) for v in sphere]

    def _bind_sphere(self, sphere):
        """The centre enters the kernels as Dr.Jit variables, not as constants, so that a new position compiles
        nothing new: pt86.Ctx.SC (patch lookup of the material) and the medium walk's centre."""
        fx = self.fx
        centre = [fx.dr.opaque(fx.mi.Float, float(v)) for v in sphere]
        fx.ctx.SC = centre
        if getattr(fx, "medium", None) is not None:
            fx.medium = dict(fx.medium, center=centre)

    def _apply_inplace(self, config):
        from coflo.geometry.surfaces import SurfaceSpec
        geom, lights, sphere = self._to_scene(config)
        fx = self.fx
        moved = sphere != self._sphere
        if moved:
            key, r = "sph.to_world", self.radius
            if key not in fx.ctx.params:
                raise KeyError(f"scene parameter {key} is not exposed")
            self._place_sphere(sphere)
            fx.ctx.params[key] = fx.mi.Transform4f.translate(sphere).scale([r, r, r])   # applied by set_geom's update
        if geom != self._geom or moved:
            fx.ctx.set_geom(geom)                       # the fixture's own in-place editor (pt86.Ctx.set_geom)
            self._bind_sphere(sphere)                   # set_geom restores constants
            specs = list(fx.specs)
            if moved:
                i = self.car.index["sph"]
                m = self.fixtures.sphere_matrix(sphere, self.radius)
                specs[i] = SurfaceSpec("sph", "sphere", m, specs[i].patch_size)
                self.car.set_pose("sph", m)
            for name, key in (("boxA", "A"), ("boxB", "B")):
                i = self.car.index[name]
                m = self._box_matrix(geom[key])
                specs[i] = SurfaceSpec(name, "box", m, specs[i].patch_size)
                self.car.set_pose(name, m)
            fx.specs = specs
            self.car.specs = tuple(specs)
        if lights != self._lights:
            fx.light_list = lights
            fx.lights = fx.pt.Lights(lights)
            pos, rgb, axis, cc = self.S.light_arrays(lights)
            fx.spots = tuple(dict(pos=pos[i], rgb=rgb[i], axis=axis[i], cos_cutoff=float(cc[i])) for i in range(len(lights)))
        fx.identity = dict(fx.identity, geometry=geom, lights=lights, sphere=sphere, state="playground")
        self._geom, self._lights, self._sphere = geom, lights, sphere

    def _rebuild(self, config):
        geom, lights, sphere = self._to_scene(config)
        self._place_sphere(sphere)                      # TourConfig builds the sphere, its spec and the medium from it
        self.fx = self.scenes_b.TourConfig(self.case, geom, lights, resolution=self.resolution, tag="playground")
        self._lobe_response()
        self.scene_builds += 1
        self._geom, self._lights, self._sphere = geom, lights, sphere

    def set_resolution(self, resolution):
        super().set_resolution(resolution)
        self.fx.camera = dict(self.fx.camera, res=self.resolution)


# ------------------------------------------------------------------------------------------- WL138 room (area)
class AreaScene(Scene):
    """WL138 area-light room: D01 room, opaque sphere, tilted rectangular area light (Phase D area:baseline)."""
    family = "area"
    up = "y"
    LIGHT_HALF = (0.38, 0.24)       # experiments/coflo139/scenes_b.AreaConfig
    LIGHT_TILT = math.pi / 6

    def __init__(self, resolution, edit_mode="inplace"):
        super().__init__(resolution, edit_mode)
        self.fixtures, self.scenes_b = experiment_modules()
        self.fixtures.add("ecro_use138")
        from opaque_views import C
        self.C = C
        # D01 room (experiments/ecro_d01/common_d01.py): x, z in [-HALF, HALF], y in [0, ROOM_H], y up
        self.half, self.height = float(getattr(C, "HALF", 1.5)), float(getattr(C, "ROOM_H", 2.0))
        self._default = dict(object=dict(pos=[float(v) for v in C.FIX_SPHERE_C], yaw=0.0),
                             light0=dict(pos=[float(v) for v in C.FIX_LIGHT["pos"]], yaw=0.0))
        self._config = copy.deepcopy(self._default)
        self._rebuild(self._config)
        self._new_carrier()
        index = [s.shape_id for s in self.fx.specs].index("object")
        self.spec_object = {index: 0}
        self.radius = float(np.linalg.norm(np.asarray(self.fx.specs[index].to_world, np.float64)[:3, 0]))
        # the fixture's own camera (V0), read from its sensor; the orbit target is the point of the optical axis
        # nearest to the sphere's reference position
        o, f, r, u = self.fx.pinhole()
        f = np.asarray(f, np.float64) / np.linalg.norm(f)
        distance = max(float((np.asarray(self._default["object"]["pos"]) - np.asarray(o, np.float64)) @ f), 0.5)
        self._camera = CAM.from_pinhole(o, f, r, u, distance)
        self._params = None

    def default_camera(self):
        return dict(self._camera)

    def _light_extent(self):
        """World half extents (x, y, z) of the tilted light rectangle."""
        hx, hy = self.LIGHT_HALF
        return np.array([hx, hy * math.sin(self.LIGHT_TILT), hy * math.cos(self.LIGHT_TILT)])

    def trained_ranges(self):
        try:
            rows = self.scenes_b.area_configs("train")
        except Exception:
            return {}
        out = {}
        for key, name in (("sphere", "object"), ("light", "light0")):
            lo, hi = _range([r[key] for r in rows])
            out[name] = dict(min=lo, max=hi)
        return out

    def describe(self):
        tr = self.trained_ranges()
        r, h, H = self.radius, self.half, self.height
        e = self._light_extent()
        objects = [dict(id="object", label="sphere", kind="sphere", radius=r, yaw=False,
                        bounds=dict(min=[-h + r, r, -h + r], max=[h - r, H - r, h - r]), trained=tr.get("object")),
                   dict(id="light0", label="area light", kind="light", yaw=False, extent=e.tolist(),
                        bounds=dict(min=[-h + e[0], e[1], -h + e[2]], max=[h - e[0], H - e[1], h - e[2]]),
                        trained=tr.get("light0"))]
        return dict(name="area", title="WL138 area-light room (area)", up="y", objects=objects, backend="coflo",
                    static=[], room=dict(min=[-h, 0.0, -h], max=[h, H, h]),
                    notes=["The light keeps its size, tilt and radiance; only its position moves."])

    def validate(self, config):
        try:
            s = np.asarray(config["object"]["pos"], np.float64)
            l = np.asarray(config["light0"]["pos"], np.float64)
            if s.shape != (3,) or l.shape != (3,) or not (np.isfinite(s).all() and np.isfinite(l).all()):
                raise ValueError("positions must be three finite numbers")
        except (KeyError, TypeError, ValueError) as e:
            return False, f"malformed configuration: {e}"
        r, h, H, eps = self.radius, self.half, self.height, 1e-3
        if abs(s[0]) > h - r - eps or abs(s[2]) > h - r - eps or not r + eps <= s[1] <= H - r - eps:
            return False, "the sphere leaves the room"
        e = self._light_extent()
        if abs(l[0]) > h - e[0] - eps or abs(l[2]) > h - e[2] - eps or not e[1] + eps <= l[1] <= H - e[1] - eps:
            return False, "the light leaves the room"
        if np.linalg.norm(l - s) < r + float(np.linalg.norm(self.LIGHT_HALF)) + 0.02:
            return False, "the light is too close to the sphere"
        return True, ""

    def _apply_inplace(self, config):
        import mitsuba as mi
        sphere = [float(v) for v in config["object"]["pos"]]
        light = [float(v) for v in config["light0"]["pos"]]
        if self._params is None:
            self._params = mi.traverse(self.fx.scene)
            for key in ("object.to_world", "light0.to_world"):
                if key not in self._params:
                    raise KeyError(f"scene parameter {key} is not exposed")
        T = mi.Transform4f
        r = self.radius
        normal = [0.0, -math.cos(self.LIGHT_TILT), math.sin(self.LIGHT_TILT)]
        target = [light[k] + normal[k] for k in range(3)]
        # the transforms AreaConfig builds: sphere = translate(centre) scale(radius); light = look_at @ scale(half)
        self._params["object.to_world"] = T.translate(sphere).scale([r, r, r])
        self._params["light0.to_world"] = T.look_at(origin=light, target=target, up=[0.0, 0.0, 1.0]) @ \
            T.scale([self.LIGHT_HALF[0], self.LIGHT_HALF[1], 1.0])
        self._params.update()
        self._follow(sphere, light)

    def _rebuild(self, config):
        self.fx = self.scenes_b.AreaConfig(config["light0"]["pos"], config["object"]["pos"], self.resolution,
                                           tag="playground")
        self.scene_builds += 2          # AreaConfig loads the scene twice (adapter scene and the reference context)
        # The fixture's response calls the scene's Mitsuba BSDFs without stating the density of their sampling; the
        # canonical response makes the same calls and states it (eval_pdf), which lets the first-hit camera share the
        # light's reflection on the glossy floor between its two estimates (TransportCamera, "direct light").
        from coflo.physical.mesh_scene import BsdfResponse
        fx = self.fx
        fx.bind = lambda si, active: BsdfResponse(si, fx.mi)
        self._list_emitters()
        self._params = None


# ------------------------------------------------------------------------------------------- WL130A A_SPH (glass)
class GlassScene(Scene):
    """WL130A A_SPH: the D01 plain room with a smooth clear glass sphere (r 0.3, ior 1.5) and a white sphere light
    (r 0.15, L 60), built by experiments/coflo139/scenes_b.DielectricRoom (the WL130B S128 room model with the light
    moved to A_SPH's position). The sphere is a dielectric domain: the backend composes with the WL130B boundary net
    (DielectricOperator, LearnK, max_internal_hits 16, as WL139 Phase D I5 / I6). Edits move the two spheres of the
    loaded scene; what belongs to their surfaces is kept.
    First-hit readout: the camera continues through the glass and takes the light that the glass throws on the room
    (the caustic) from ray records (coflo.transport.delta_chains); the state holds the further bounces. The second-hit
    readout has a camera pass of its own (glass_camera.GlassCamera), which finds the caustic by rays towards the glass."""
    family = "glass"
    up = "y"
    RADIUS, LIGHT_RADIUS = 0.30, 0.15
    BOUNDARY_SEED, MAX_INTERNAL_HITS = 13001, 16        # WL139 Phase D protocol "dielectric"
    CAMERA = dict(origin=[0.0, 1.15, 3.3], target=[0.0, 0.45, -0.2], fov_deg=46.0)    # WL130A / D01 view V0
    # training configurations of coflo_playground/train_glass.py: sphere and light centres with x, z in [-1, 1]
    # at the A_SPH heights
    TRAINED = dict(object=dict(min=[-1.0, 0.45, -1.0], max=[1.0, 0.45, 1.0]),
                   light0=dict(min=[-1.0, 1.65, -1.0], max=[1.0, 1.65, 1.0]))

    def __init__(self, resolution, edit_mode="inplace"):
        super().__init__(resolution, edit_mode)
        self.fixtures, self.scenes_b = experiment_modules()
        self.half, self.height, self.radius = 1.5, 2.0, self.RADIUS     # D01 room: x, z in [-1.5, 1.5], y in [0, 2]
        self._default = dict(object=dict(pos=[0.0, 0.45, 0.0], yaw=0.0), light0=dict(pos=[0.45, 1.65, -0.60], yaw=0.0))
        self._config = copy.deepcopy(self._default)
        self._rebuild(self._config)
        self._new_carrier()
        index = [s.shape_id for s in self.fx.specs].index("object")
        self.spec_object = {index: 0}

    def default_camera(self):
        return dict(self.CAMERA)

    def trained_ranges(self):
        return copy.deepcopy(self.TRAINED)

    def describe(self):
        r, rl, h, H = self.RADIUS, self.LIGHT_RADIUS, self.half, self.height
        tr = self.trained_ranges()
        objects = [dict(id="object", label="glass sphere", kind="sphere", radius=r, yaw=False,
                        bounds=dict(min=[-h + r, r, -h + r], max=[h - r, H - r, h - r]), trained=tr["object"]),
                   dict(id="light0", label="sphere light", kind="light", yaw=False,
                        bounds=dict(min=[-h + rl, rl, -h + rl], max=[h - rl, H - rl, h - rl]), trained=tr["light0"])]
        return dict(name="glass", title="WL130A A_SPH glass sphere room (glass)", up="y", objects=objects,
                    backend="coflo", static=[], room=dict(min=[-h, 0.0, -h], max=[h, H, h]),
                    notes=["The generator was trained with the targets on the glass boundary removed; its output there "
                           "is set to zero, so the learned arm reaches the glass only through the coupled rays.",
                           "Training moved the sphere and the light horizontally at the A_SPH heights."])

    def validate(self, config):
        try:
            s = np.asarray(config["object"]["pos"], np.float64)
            l = np.asarray(config["light0"]["pos"], np.float64)
            if s.shape != (3,) or l.shape != (3,) or not (np.isfinite(s).all() and np.isfinite(l).all()):
                raise ValueError("positions must be three finite numbers")
        except (KeyError, TypeError, ValueError) as e:
            return False, f"malformed configuration: {e}"
        h, H, eps = self.half, self.height, 1e-3
        for p, r, name in ((s, self.RADIUS, "sphere"), (l, self.LIGHT_RADIUS, "light")):
            if abs(p[0]) > h - r - eps or abs(p[2]) > h - r - eps or not r + eps <= p[1] <= H - r - eps:
                return False, f"the {name} leaves the room"
        if np.linalg.norm(l - s) < self.RADIUS + self.LIGHT_RADIUS + 0.02:
            return False, "the light is too close to the sphere"
        return True, ""

    def _apply_inplace(self, config):
        import mitsuba as mi
        sphere, light = ([float(v) for v in config[k]["pos"]] for k in ("object", "light0"))
        if self._params is None:
            self._params = mi.traverse(self.fx.scene)
            for key in ("object.to_world", "light0.to_world"):
                if key not in self._params:
                    raise KeyError(f"scene parameter {key} is not exposed")
        T = mi.Transform4f
        self._params["object.to_world"] = T.translate(sphere).scale([self.RADIUS] * 3)
        self._params["light0.to_world"] = T.translate(light).scale([self.LIGHT_RADIUS] * 3)
        self._params.update()
        cfg = self.fx.ctx.cfg                               # what the second-hit camera reads the light from
        cfg["object"]["c"], cfg["lights"][0]["pos"] = sphere, light
        self._follow(sphere, light)

    def _rebuild(self, config):
        self.fx = self.scenes_b.DielectricRoom(self.resolution, sphere=[float(v) for v in config["object"]["pos"]],
                                               light=[float(v) for v in config["light0"]["pos"]], tag="playground")
        self.scene_builds += 1
        self._list_emitters()
        self._params = None

    def transport_camera(self, view, spp, seed, batch, readout="first", **options):
        if readout == "first":
            return super().transport_camera(view, spp, seed, batch, readout, **options)
        from .glass_camera import GlassCamera
        light = self.fx.ctx.cfg["lights"][0]
        return GlassCamera(self.fx, self.car, spp, seed, batch, view,
                           light=dict(center=light["pos"], radius=self.LIGHT_RADIUS, radiance=light["L"]),
                           glass=dict(center=self.fx.sphere_center, radius=self.fx.sphere_radius))

    def dielectric(self, net, interface="rays", atoms=None):
        """The glass sphere's DielectricOperator for the current scene and carrier (WL139 Phase D I5 / I6). interface:
        how it meets the room, "rays" (the light that reaches the glass and leaves it stays rays: traced coupling) or
        "state" (both on the boundary's lattices: the one state of the first-hit readout, link coupling; the backend
        takes its response drawn once, coflo.transport.domain_factor.CompiledDomain). There ``atoms`` atoms are drawn
        from the boundary's state (default: the packets of the composition), one per equal step of its flux, and those
        that have lost most of their flux to the outside end early without bias: after two hits inside, a few per cent
        of the light are left, which every atom would otherwise follow through all the others."""
        from coflo.materials.dielectric import LearnK
        from coflo.transport.domain import DielectricOperator
        dom, rig = self.fx.dielectric_domain()
        spec = [s.shape_id for s in self.fx.specs].index("object")
        state = dict(state_atoms=atoms, stratified=True, roulette=.1, rest=1e-4) if interface == "state" else {}
        return DielectricOperator(self.car, spec, dom, rig, LearnK(dom, net), max_internal_hits=self.MAX_INTERNAL_HITS,
                                  interface=interface, **state)

    def glass_patches(self):
        return self.car.patch_surface == self.car.index["object"]


# ------------------------------------------------------------------------------------------- WL141A cushion room
class CushionScene(Scene):
    """WL141A cushion room: the LR3 cushion (a triangle mesh with texture coordinates) and the cube of WL141 in a closed
    diffuse room under a rectangular area light. partition: how the two meshes are cut into patches, 'atlas' (WL141A,
    asset texture coordinates; the default mesh partition by the owner's decision of 2026-12-24) or 'grid' (WL141
    candidate)."""
    family = "cushion"
    up = "z"
    reconstruct = True                  # the readout WL141 and WL141A report for these partitions (R)
    DEPTH = 8                           # path orders in the image (WL141)
    OBJECTS = ("cushion", "cube")
    LIGHT_Z = 2.38                      # scene141.scene_dict: the light hangs 2 cm below the ceiling
    GAP = 1e-3

    def __init__(self, resolution, edit_mode="inplace", partition="atlas"):
        super().__init__(resolution, edit_mode)
        if partition not in PARTITIONS:
            raise ValueError(f"unknown partition {partition!r}; choose one of {PARTITIONS}")
        self.partition = partition
        self.S, self.RR = cushion_modules()
        self.options = self.RR.OPTIONS["atlas" if partition == "atlas" else "candidate"]
        self.meshes, poses, self.sizes, _ = self.RR.room("cushion")
        rest = poses["rest"]
        turn = {"cushion": 0.0, "cube": 0.5}            # yaw contained in the rest pose (scene141.POSES)
        self._base, self.half = {}, {}                  # rotation at yaw 0 and half extents in that frame
        for k in self.OBJECTS:
            self._base[k] = rules.box_axes(turn[k]) @ rest[k][:3, :3]
            v = self.meshes[k][0] @ self._base[k].T     # both meshes are centred on their origin
            self.half[k] = [float(x) for x in np.abs(v).max(0)]
        self._default = {k: dict(pos=[float(x) for x in rest[k][:3, 3]], yaw=turn[k]) for k in self.OBJECTS}
        self._config = copy.deepcopy(self._default)
        self._rebuild(self._config)
        self._new_carrier()
        names = [s.shape_id for s in self.fx.specs]
        self.spec_object = {names.index(k): i for i, k in enumerate(self.OBJECTS)}

    def _poses(self, config):
        out = {}
        for k in self.OBJECTS:
            m = np.eye(4)
            m[:3, :3] = rules.box_axes(float(config[k].get("yaw", 0.0))).T @ self._base[k]
            m[:3, 3] = [float(v) for v in config[k]["pos"]]
            out[k] = m
        return out

    def default_camera(self):
        return dict(origin=[0.15, -1.42, 1.25], target=[0.05, 0.3, 0.62], fov_deg=52.0)     # scene141.scene_dict

    def describe(self):
        x, y, z = self.S.ROOM
        objects = []
        for k in self.OBJECTS:
            h = self.half[k]
            objects.append(dict(id=k, label=k, kind="box", half=h, yaw=True, trained=None,
                                bounds=dict(min=[-x, -y, 0.0], max=[x, y, self.LIGHT_Z])))
        cut = {"grid": "grid (WL141 candidate)", "atlas": "UV atlas (WL141A)"}[self.partition]
        return dict(name="cushion", title="WL141A cushion room (cushion)", up="z", objects=objects, backend="coflo",
                    static=[], room=dict(min=[-x, -y, 0.0], max=[x, y, z]), partition=self.partition,
                    notes=[f"Mesh partition: {cut}.",
                           "No Global generator was trained for this room: the state is built from physical operators, "
                           f"order by order up to n = {self.DEPTH}; later bounces are missing.",
                           "The light is fixed."])

    def validate(self, config):
        try:
            poses = self._poses(config)
            if not all(np.isfinite(m).all() for m in poses.values()):
                raise ValueError("poses must be finite")
        except (KeyError, TypeError, ValueError) as e:
            return False, f"malformed configuration: {e}"
        x, y, _ = self.S.ROOM
        for k, m in poses.items():
            v = self.meshes[k][0] @ m[:3, :3].T + m[:3, 3]
            lo, hi = v.min(0), v.max(0)
            if (lo < np.array([-x, -y, 0.0]) + self.GAP).any() or (hi > np.array([x, y, self.LIGHT_Z]) - self.GAP).any():
                return False, f"the {k} leaves the room"
        box = [(poses[k][:3, 3], rules.box_axes(float(config[k].get("yaw", 0.0))), np.asarray(self.half[k]))
               for k in self.OBJECTS]
        if not rules.obb_separated(*box[0], *box[1], self.GAP):
            return False, "the bounding boxes of the cushion and the cube intersect"
        return True, ""

    def group_scale(self):
        import torch
        from coflo.physical.cuda_kernel import upload
        car, albedo = self.car, [self.S.ALBEDO[s.shape_id] for s in self.fx.specs]
        return lambda patch, q: (torch.zeros(len(patch), dtype=torch.long, device="cuda"), upload(albedo, torch.float64)[car.patch_surface[patch]])

    def hit_material(self):
        return None                         # group_scale() is a table lookup by surface here: nothing to save

    def _specs(self, specs, poses):
        """The adapter's surface list with the two meshes carried in their object frames at the given poses."""
        from coflo.geometry.mesh import MeshData
        from coflo.geometry.surfaces import SurfaceSpec
        out = []
        for s in specs:
            if s.shape_id in poses:
                V, F, N, UV = self.meshes[s.shape_id]
                data = MeshData(V, F, N, UV) if self.partition == "atlas" else MeshData(V, F, N)
                s = SurfaceSpec(s.shape_id, "mesh", tuple(poses[s.shape_id].reshape(-1).tolist()), s.patch_size, data,
                                **self.options)
            out.append(s)
        return out

    def _apply_inplace(self, config):
        import mitsuba as mi
        poses = self._poses(config)
        if self._params is None:
            self._params = mi.traverse(self.fx.scene)
        flat = lambda a: mi.Float(np.ascontiguousarray(a, np.float32).reshape(-1))
        normals = {}
        for k, m in poses.items():
            if np.array_equal(m, self._placed[k]):
                continue
            V, _, N, _ = self.meshes[k]
            self._params[f"{k}.vertex_positions"] = flat(V @ m[:3, :3].T + m[:3, 3])
            if N is not None:
                normals[k] = flat(N @ m[:3, :3].T)
        self._params.update()
        # Mitsuba recomputes the vertex normals of a mesh whose positions changed: the asset's own ones are set after it
        for k, n in normals.items():
            self._params[f"{k}.vertex_normals"] = n
        if normals:
            self._params.update()
        for k, m in poses.items():
            self.car.set_pose(k, m)
        self._placed = poses

    def _rebuild(self, config):
        import tempfile
        import mitsuba as mi
        from coflo.physical.mesh_scene import MeshSceneAdapter
        poses = self._poses(config)
        with tempfile.TemporaryDirectory() as folder:
            d = self.S.scene_dict("mesh", poses, {k: v[:3] for k, v in self.meshes.items()}, self.resolution, folder=folder)
            scene = mi.load_dict(d)
        self.fx = MeshSceneAdapter(scene, self.S.WALL_PATCH, sizes=dict(self.sizes))
        self.fx.specs = self._specs(self.fx.specs, poses)
        self.scene_builds += 1
        self._params, self._placed = None, poses


def make(name, resolution, edit_mode="inplace", partition="atlas"):
    """The named scene, ready for edits (Scene.settle)."""
    return _make(name, resolution, edit_mode, partition).settle()


def _make(name, resolution, edit_mode, partition):
    if name == "cushion":
        return CushionScene(resolution, edit_mode, partition)
    if name in ("near", "sss"):
        return TourScene(name, resolution, edit_mode)
    if name == "area":
        return AreaScene(resolution, edit_mode)
    if name == "glass":
        return GlassScene(resolution, edit_mode)
    raise ValueError(f"unknown scene {name!r}; choose one of {SCENES}")
