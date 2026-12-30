"""scene.py: a mesh scene of worklogs 140 and 140A (LR3, BMW27) in the renderer as it is by default (links between clusters of patches, states that hold the directions that are worth it), and what a generator reads there.
From fast.py of worklog 140B, for the renderer without ``small`` (worklog 156A).

    Scene(name)                         the loaded scene on the atlas patches of 140A, with its moving objects (moves.json)
      .compile()                        the responses of its own materials in rotation form, their descriptors, the spatial weights
      .place({group: (shift, turn)})    whole objects stand elsewhere: shift in scene units, turn in degrees about the vertical axis through their middle; groups that are not named stand at rest
    Lean(scene)                         the relation and the source state of the renderer, for what a generator reads

Carriers and responses are kept in COFLO140C_KEPT: the atlas of BMW27 takes minutes."""

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "coflo140")]

import coflo                                                            # noqa: E402, F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi                                                    # noqa: E402
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402

mi.set_variant("cuda_ad_rgb")
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("COFLO140C_DEVICE", .75)))

import scenes                                                           # noqa: E402  (experiments/coflo140)
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.response_sampling import point_response, scene_lobes   # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.training import global_training as GT                       # noqa: E402
from coflo.transport.generator import GlobalGenerator, response_features                 # noqa: E402
from coflo.transport.kept_factors import KeptFactors                    # noqa: E402
from coflo.transport.lobes import node_shares                           # noqa: E402
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights   # noqa: E402
from coflo.transport.split_states import PRICE, SplitResponse            # noqa: E402

KEPT = Path(os.environ.get("COFLO140C_KEPT", ROOT / "results" / "coflo140c" / "kept"))
MOVES = json.loads((HERE / "moves.json").read_text(encoding="utf8"))
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.1f}]", *a, f"| torch {torch.cuda.memory_allocated() / 1e9:.1f} now, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB at most", flush=True)


class Scene:
    def __init__(self, name):
        self.name, self.P = name, scenes.protocol(ROOT / "experiments" / "coflo140" / f"atlas_{name}.json")
        self.P["out"] = os.path.relpath(KEPT / name, scenes.ROOT)
        self.adapter = scenes.adapter(self.P, mi)
        self.carrier = car = scenes.kept_carrier(self.P, self.adapter, lambda: SurfaceCarrier(self.adapter.specs, device="cuda"))
        self.groups = MaterialGroups(self.adapter, car)
        self.names = [s.shape_id for s in car.specs]
        self.objects = {g: self._on(d["shapes"]) for g, d in MOVES[name]["groups"].items()}
        c = self.centres()
        self.middle = {g: ((c[on].min(0).values + c[on].max(0).values) / 2).cpu().numpy() for g, on in self.objects.items()}
        lo, hi = c.min(0).values, c.max(0).values
        self.frame = ((lo + hi) / 2).tolist(), float((hi - lo).max() / 2)
        say(name, car.NP, "patches on", len(self.names), "surfaces,", len(self.groups), "materials")

    def _on(self, shapes):
        """[NP] bool: the patches of these shapes."""
        which = torch.tensor([self.names.index(n) for n in shapes], device="cuda")
        return torch.isin(self.carrier.patch_surface, which)

    def centres(self):
        car, n = self.carrier, self.carrier.NP
        return car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"), torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))[0]

    def compile(self, per_node=1024, seed=7):
        """The responses of the material groups (the scene's own BSDFs), as experiments/coflo150/dining.py compiles them."""
        car, folder = self.carrier, KEPT / self.name / "responses"
        reps = self.groups.representatives(per_group=1, seed=seed)
        self.operators, features = {}, {}
        folder.mkdir(parents=True, exist_ok=True)
        for g in sorted(reps):
            path = folder / f"{g}_{per_node}_{seed}.pt"
            if path.is_file():
                d = torch.load(path, map_location="cuda", weights_only=False)
                if d["bsdf"] != self.groups.info[g]["text"]:
                    raise SystemExit(f"{path} is the response of another material")
                op = object.__new__(RotationOperator)
                op.nz, op.nphi, op.shape, op.spectrum = car.nz, car.nphi, d["shape"], d["spectrum"]
                self.operators[g], features[g] = op, d["features"]
                continue
            p, q, scale = reps[g][0]
            K = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(self.adapter, car, p, q, scale, seed=seed + g)], per_node, seed=seed + 31 * g)
            features[g] = response_features(K)
            self.operators[g] = op = RotationOperator(K, car.nz, car.nphi)
            torch.save(dict(shape=op.shape, spectrum=op.spectrum, features=features[g], bsdf=self.groups.info[g]["text"]), path)
            del K
        self.spatial = SpatialWeights(car, 7, 5, self.groups.group_scale, per_node=64, seed=seed + 1)
        self.features = GT.patch_response_features(car, self.groups.group_scale, self.operators, features)
        say("responses of", len(self.operators), "materials")
        return self

    def poses(self, moves):
        """{shape: [4, 4]} for {group: (shift, turn)}."""
        out = {}
        for g, (shift, turn) in moves.items():
            a, c = math.radians(turn), self.middle[g]
            R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, c - R @ c + np.array(shift, float)
            out.update({n: M for n in MOVES[self.name]["groups"][g]["shapes"]})
        return out

    def place(self, moves, mitsuba=True):
        rest = {n: np.eye(4) for d in MOVES[self.name]["groups"].values() for n in d["shapes"]}
        self.adapter.place(self.carrier, {**rest, **self.poses(moves)}, mitsuba=mitsuba)

    def test(self, name):
        """({group: (shift, turn)}, the patches that move) of a test of moves.json; "rest": none."""
        if name == "rest":
            return {}, torch.zeros(self.carrier.NP, dtype=torch.bool, device="cuda")
        e = next(e for e in MOVES[self.name]["tests"] if e["name"] == name)
        return {e["group"]: (e.get("shift", [0, 0, 0]), e.get("turn", 0.))}, self.objects[e["group"]]


def lobes_of(scene, price=PRICE):
    """The lobes by which FirstHitRenderer refines the links: a surface whose states hold no direction anywhere passes none on (there)."""
    car, lobes = scene.carrier, scene_lobes(scene.adapter, scene.carrier)
    if price is None:
        return lobes
    split = SplitResponse(car, scene.operators, scene.spatial, price=price).split
    keeps = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda")
    keeps[car.patch_surface[torch.cat((split.full_patches, split.lobed_patches))]] = True
    return torch.where(keeps, lobes, torch.full_like(lobes, math.inf))


def fluxes(state):
    """(flux per direction bin [NP, NB, 3], flux per place node [NP, s^2, 3]) of an outgoing split state (as experiments/coflo150/teach.py)."""
    split, car, (s, a) = state.split, state.carrier, state.nodes
    share = node_shares(car.nz, car.nphi, a, car.device).view(car.nz, 1, -1).sum(2).expand(-1, car.nphi).reshape(-1).float()
    bins, places = torch.zeros((car.NP, car.NB, 3), device=car.device), torch.zeros((car.NP, s * s, 3), device=car.device)
    total = state.flat.float()
    places[split.flat_patches] = total
    bins[split.flat_patches] = total.sum(1, keepdim=True) * share[None, :, None]
    if state.full is not None:
        raise NotImplementedError("full patches")
    for part, z in zip(split.parts, state.held):
        for k in torch.arange(len(part), device=car.device).split(128):
            x = part.op.table(z[k].contiguous(), torch.empty((len(k), car.NB, s * s, a * a, 3), dtype=torch.float32, device=car.device))
            bins.index_add_(0, part.patches[k], x.sum((2, 3)))
            places.index_add_(0, part.patches[k], x.sum((1, 3)))
    return bins, places


class Nothing:
    """In the generator's place: no learned state. The composition then ends with the explicit third bounce."""

    start = "s"

    def __init__(self, states):
        self.states = states

    def incident(self, geometry, source, into=None):
        if into is not None:
            return into
        E = self.states.incident()
        E.values.zero_()
        return E


class Lean:
    """The part of the renderer that makes a generator's inputs: the relation of the renderer at this ``price``, and a source state that keeps the flux alone beside its moments. No image comes from it."""

    def __init__(self, scene, price=PRICE):
        self.scene = scene
        self.r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, GlobalGenerator().to("cuda").eval(), (scene.features, scene.frame), clusters=True, price=math.inf, sky=None, reconstructor=None,
                                  lobes=lobes_of(scene, price), curved=False, chains=False)
        self.facts = dict(patches=int(scene.carrier.NP), on_kernels=self.r.tracer is not None, untraced=self.r.untraced, price=price)
        gc.collect()
        torch.cuda.empty_cache()
        self.hold = [torch.empty((scene.carrier.NP,) * 2, dtype=torch.float32, device="cuda") for _ in range(2)]      # the relation's two tables of form factors, 1.3 GB each in BMW27, stay in one place

    @torch.no_grad()
    def inputs(self, state=False):
        """(PatchGeometry, SimpleNamespace(moments)) at the present poses; state: and the source state."""
        r, rel = self.r, self.r.coupling.rel
        r.coupling._tables.pop("geometry", None)
        r._follow()
        r.coupling.update()
        s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None)
        if rel._far is None:
            rel._far = self.hold[0].zero_()
            rel.program.far_factors(rel.stood, rel._given[1], rel._stood_links, rel._far)
        rel._blank = self.hold[1].copy_(rel._far)
        out = r.coupling.patch_geometry(*r.local), SimpleNamespace(moments=s.moments)
        return (*out, s) if state else out


@torch.no_grad()
def seen(scene):
    """[H, W]: the patch that the middle of every pixel meets first, -1 where there is none (experiments/coflo140b/partition.py)."""
    import drjit as dr
    from coflo.physical.interop import index_torch, to_torch3
    from coflo.physical.tracing import facing, sided
    ad, car, (W, H) = scene.adapter, scene.carrier, scene.adapter.resolution
    n = dr.arange(mi.UInt32, W * H)
    ray, _ = ad.sensor.sample_ray(0., .5, mi.Point2f((mi.Float(n % W) + .5) / W, (mi.Float(n // W) + .5) / H), mi.Point2f(.5))
    si = ad.scene.ray_intersect(mi.Ray3f(ray))
    index = ad.shape_index(si)
    if sided(ad):
        si = facing(ad, si, index, ray.d)
    surface, point, d, prim = index_torch(index), to_torch3(si.p), to_torch3(ray.d), index_torch(si.prim_index)
    on = torch.nonzero(si.is_valid().torch().bool() & (surface < len(car.specs)))[:, 0]
    patch = torch.full((W * H,), -1, dtype=torch.int32, device="cuda")
    patch[on] = car.address(surface[on], point[on], -d[on], prim[on])[0].int()
    return patch.view(H, W).cpu().numpy()


class Exact:
    """In the generator's place, a control that learns nothing: the Global state e_3 + .. + e_(depth-2) itself, composed order by order from the source state by the renderer's own S and C. What a picture with it is off by is
    not the generator's."""

    renewed, start = 0, "s"

    def __init__(self, renderer, depth):
        self.renderer, self.depth = renderer, depth

    def follow(self, *a):
        pass

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        r = self.renderer
        total, kept = r.states.incident(), source.values.cpu()
        for k in range(2, self.depth - 1):
            out = r.states.respond(source)
            r.coupling.apply(out, source, over=True)
            del out
            if k >= 3:
                total.values.add_(source.values)
        source.values.copy_(kept)
        if into is None:
            return total
        into.values.add_(total.values)
        return into
