"""fast.py: a mesh scene of worklogs 140 and 140A (LR3, BMW27) in the first-hit pipeline as WL146 to 154 left it: links between clusters of patches, states that hold the numbers of a lobe, the source
state from points, factors that are kept, the kernels' own tracer. Nothing of coflo/ is changed or replaced here.

    Scene(name)                         the loaded scene on the atlas patches of 140A, with its moving objects (moves.json)
      .compile()                        the responses of its own materials in rotation form, their descriptors, the spatial weights
      .place({group: (shift, turn)})    whole objects stand elsewhere: shift in scene units, turn in degrees about the vertical axis through their middle; groups that are not named stand at rest
    Fast(scene, generator, ..)          coflo.rendering.first_hit.FirstHitRenderer of the scene
      .generated(factors)               the light S E that the generator's state sends from every patch at the present poses

Carriers and responses are kept in COFLO140B_KEPT: the atlas of BMW27 takes minutes."""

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
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("COFLO140B_DEVICE", .9)))

import scenes                                                           # noqa: E402  (experiments/coflo140)
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.response_sampling import point_response, scene_lobes   # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.training import global_training as GT                       # noqa: E402
from coflo.transport.generator import response_features                 # noqa: E402
from coflo.transport.kept_factors import KeptFactors                    # noqa: E402
from coflo.transport.lobes import node_shares                           # noqa: E402
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights   # noqa: E402
from coflo.transport.split_states import diffuse_albedo, smallest_patches   # noqa: E402

KEPT = Path(os.environ.get("COFLO140B_KEPT", ROOT / "results" / "coflo140b" / "kept"))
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


def lobes_of(scene, small):
    """The lobes by which FirstHitRenderer refines the links, with ``small``: a surface whose states hold no direction anywhere passes none on (there)."""
    car, lobes = scene.carrier, scene_lobes(scene.adapter, scene.carrier)
    if small is None:
        return lobes
    glossy = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
    for g, K in scene.operators.items():
        if diffuse_albedo(K, .02) is None:
            glossy |= scene.groups.patch_group == g
    keeps = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda")
    keeps[car.patch_surface[glossy & ~smallest_patches(car, small)]] = True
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


class Fast:
    def __init__(self, scene, generator, features=None, frame=None, small=None, **settings):
        self.scene = scene
        self.r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, generator, (scene.features if features is None else features, scene.frame if frame is None else frame),
                                  **dict(dict(clusters=True, small=small), **settings))
        split = self.r.states.split
        self.facts = dict(patches=int(scene.carrier.NP), flat=len(split.flat_patches), glossy=len(split.lobed_patches), parts=[(len(p), int(p.op.numbers)) for p in split.parts],
                          chain_patches=0 if self.r.chains is None else len(self.r.chains.patches), kernels=self.r.tracer is not None, untraced=self.r.untraced, all_on_kernels=bool(self.r.on_kernels), small=small)
        self.source = None

    def factors(self, model, tolerance=.1):
        """The factors of a generator, kept from build to build. This one asks at once how many it had to make again."""
        return KeptFactors(model, self.r.states, tolerance, wait=True)

    def use(self, factors):
        """The renderer's builds take this generator from here on."""
        self.r.factors, self.r.generator = factors, getattr(factors, "model", factors)
        return self

    @torch.no_grad()
    def inputs(self):
        """(PatchGeometry, what the generator reads of the source state: its bin moments) at the present poses, as a build makes them."""
        r = self.r
        r._follow()
        r.coupling.update()
        geometry = r.coupling.patch_geometry(*r.local)
        s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None if r.chains is None else r.chains.patches)
        return geometry, SimpleNamespace(moments=s.moments)             # (the state itself, 4 GB in BMW27, is let go)

    @torch.no_grad()
    def generated(self, factors, inputs=None):
        """(flux per direction bin [NP, NB, 3], per place [NP, 25, 3]) of S E at the present poses: E as a build makes it, the responses as the build has them."""
        geometry, s = self.inputs() if inputs is None else inputs
        E = factors.incident(geometry, s)
        out = self.r.states.respond(E)
        del E
        return fluxes(out)


class Lean(Fast):
    """The part of the renderer that makes a generator's inputs, for a training: the same relation (its links are refined by the lobes that the renderer with ``small`` uses), and a source state that keeps the flux
    alone beside its moments. No image comes from it."""

    def __init__(self, scene, generator, features=None, frame=None, small=None, quick=True):
        """quick: the covered parts of the patches are asked by kernels from the carrier's own shapes. The renderer asks the scene's rays, on tensors, where a lamp is a mesh, as in both scenes here: 0.4 s a placement in LR3,
        95 % of all inputs. The two agree as long as no lamp lies on a patch (same_inputs.py compares them)."""
        import coflo.transport.exposure as exposure
        kept = exposure.scene_exposure
        if quick:
            exposure.scene_exposure = lambda adapter, carrier, **settings: exposure.Exposure(carrier, None, **settings)
        try:
            super().__init__(scene, generator, features, frame, small=1., lobes=lobes_of(scene, small), curved=False, chains=False)
        finally:
            exposure.scene_exposure = kept
        self.facts.update(small=small, quick=quick)
