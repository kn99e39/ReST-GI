"""ship.py: WL158: the Spaceship (datasets/Spaceship, 640 x 360) for the first-hit renderer: scene, carrier, responses, generator, and the motion that the NRC reference point was measured with (C:/Projects/NRC_Scenes, README_SCENES.md): the ship with
all that is on it rises by 0.3 (group 0) and turns by 30 degrees about the upright axis through its middle (group 1), path_of of experiments/coflo150.

COFLO158_BUDGET: patches of a surface at most, by its area (coflo.physical.mesh_scene.budget_sizes); the protocol of worklog 140 has 4,096, which gives the two sheets of the backdrop, 80 m wide, 12,696 of the scene's 16,377 patches.
The carrier of another budget is kept beside the responses.
COFLO158_PARTS: the folder of worklog 140A with spaceship/ and spaceship_glass/ (carriers, the boundary network of the glass) and the generators. COFLO158_KEPT: where compiled responses are kept.
COFLO158_GENERATOR: the Global generator that views.py and against.py render with (none: without one). COFLO158_PATHS: along how many directions a camera path goes on from its first narrow lobe."""
import copy, json, math, os, sys, time
from pathlib import Path
import coflo                                                            # noqa: F401  (first)
import mitsuba as mi
import numpy as np
import torch
mi.set_variant("cuda_ad_rgb")
import drjit as dr                                                      # noqa: E402
dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                        # wrong float32 sums on the RTX 5080 (worklog 144, 4.9)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("COFLO158_DEVICE", .75)))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("coflo140",)]
import scenes                                                           # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.training import global_training as GT                        # noqa: E402
from coflo.transport.generator import response_features                 # noqa: E402
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights     # noqa: E402

PARTS = Path(os.environ.get("COFLO158_PARTS", "C:/Projects/ReST-GI_wt144/results/coflo140a"))
KEPT = Path(os.environ.get("COFLO158_KEPT", "C:/Projects/ReST-GI/results/spaceship/kept"))
BUDGET = int(os.environ.get("COFLO158_BUDGET", 256))
BARE = "C:/Projects/ReST-GI/results/spaceship/no_glass.xml"             # the scene file without the canopy
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, f"| torch {torch.cuda.memory_allocated() / 1e9:.1f} now, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB at most", flush=True)


def path_of(k, frames=48):
    return [.5 + .5 * math.sin(2 * math.pi * (k / frames + p)) for p in (0., .25)]


def with_charts_of(file, specs):
    """SurfaceCarrier(specs) with the atlas charts that a kept carrier has already of the shapes whose patches are of the same size (the ship's 85 take longer than ten minutes)."""
    from coflo.geometry import surfaces
    made, old = surfaces.AtlasChart, torch.load(file, map_location="cuda", weights_only=False)["carrier"]
    kept = {id(x.mesh): old._charts[old.index[x.shape_id]][0] for x in specs if x.kind == "mesh" for y in (old.specs[old.index[x.shape_id]],)
            if (x.patch_size, x.two_sided, x.to_world, x.atlas) == (y.patch_size, y.two_sided, y.to_world, y.atlas) and np.array_equal(x.mesh.vertices, y.mesh.vertices) and np.array_equal(x.mesh.faces, y.mesh.faces)}

    class Kind(type):
        def __instancecheck__(cls, x):
            return isinstance(x, made)

    class Kept(metaclass=Kind):
        def __new__(cls, mesh, *a, **k):
            return kept.get(id(mesh)) or made(mesh, *a, **k)
    surfaces.AtlasChart = Kept
    try:
        return SurfaceCarrier(specs, device="cuda")
    finally:
        surfaces.AtlasChart = made


class Ship:
    def __init__(self, glass=False, size=(640, 360)):
        name = "spaceship_glass" if glass else "spaceship"
        self.P = scenes.protocol(scenes.ROOT / "experiments" / "coflo140" / f"atlas_{name}.json")
        self.kept = KEPT / f"{name}_{BUDGET}"
        what = torch.load(PARTS / name / "spaceship_carrier.pt", map_location="cpu", weights_only=False)["what"]
        sizes = dict(zip(what["shapes"], what["sizes"]))
        if BUDGET != 4096:                                                                          # (sqrt(area / budget): from the sizes of the protocol, since shape.surface_area() does not come back here)
            sizes = {n: max(size * math.sqrt(4096 / BUDGET), self.P["patch_size"]) if size > self.P["patch_size"] else size for n, size in sizes.items()}
        self.P.update(out=os.path.relpath(PARTS / name if BUDGET == 4096 else self.kept, scenes.ROOT), surface_budget=None, sizes=sizes)
        scenes.SCENES["spaceship"] = dict(path=str(scenes.ROOT / "datasets/Spaceship/scene.xml") if glass else BARE, resolution=size)
        if glass:
            scenes.SCENES["spaceship"]["path"] = "C:/Projects/ReST-GI/datasets/Spaceship/scene.xml"
        self.glass, self.adapter = glass, scenes.adapter(self.P, mi)
        self.carrier = car = scenes.kept_carrier(self.P, self.adapter, lambda: with_charts_of(PARTS / name / "spaceship_carrier.pt", self.adapter.specs))
        self.groups = MaterialGroups(self.adapter, car)
        clear = torch.tensor([s.shape_id in getattr(self.adapter, "boundaries", {}) for s in car.specs], device="cuda")
        self.clear = clear[car.patch_surface]                                                       # the patches of glass objects: no surface response, a domain's
        ids = [s.id() for s in self.adapter.mitsuba_scene.shapes()]
        stand = lambda n: n.startswith("Backdrop") or any(s.id() == n and not s.is_mesh() for s in self.adapter.mitsuba_scene.shapes())
        self.moving = [n for n in ids if not stand(n)]
        box = [s.bbox() for s in self.adapter.mitsuba_scene.shapes() if s.id() in self.moving]
        self.middle = (np.min([np.array(b.min) for b in box], 0) + np.max([np.array(b.max) for b in box], 0)) / 2
        say(car.NP, "patches on", len(car.specs), "surfaces,", len(self.groups), "materials,", len(self.moving), "shapes move about", self.middle.round(3))

    def compile(self, per_node=1024, seed=7):
        """The responses of the material groups (the scene's own BSDFs), kept."""
        car, (self.operators, features) = self.carrier, ({}, {})
        KEPT.mkdir(parents=True, exist_ok=True)
        reps = self.groups.representatives(per_group=1, seed=seed)
        glass = set(self.groups.patch_group[self.clear].tolist())
        for g in sorted(k for k in reps if k not in glass):
            path = KEPT / f"{'glass' if self.glass else 'bare'}_{g}_{per_node}_{seed}.pt"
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
        def group_scale(patch, q):
            group, scale = self.groups.group_scale(patch, q)
            return torch.where(self.clear[patch], torch.full_like(group, -1), group), scale
        group_scale.at_hit = self.groups.at_hit                                                     # (the camera finds the material of a read point itself; glass is never one)
        self.spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=seed + 1)
        self.features = GT.patch_response_features(car, group_scale, self.operators, features)
        c = car.rays(torch.arange(car.NP, device="cuda"), torch.zeros(car.NP, dtype=torch.long, device="cuda"), torch.full((car.NP, 4), .5, dtype=torch.float64, device="cuda"))[0]
        lo, hi = c.min(0).values, c.max(0).values
        self.frame = ((lo + hi) / 2).tolist(), float((hi - lo).max() / 2)
        say("responses of", len(self.operators), "materials")
        return self

    def pose(self, v):
        """{shape id: [4, 4]} of the ship's shapes at the two numbers of path_of."""
        a = math.radians(30. * v[1])
        R, M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]), np.eye(4)
        M[:3, :3], M[:3, 3] = R, self.middle - R @ self.middle + np.array([0, .3 * v[0], 0])
        return {n: M for n in self.moving}                                              # (two small lamps in the cabin among them, which are no surfaces of the carrier)

    def place(self, v, mitsuba=False):
        self.adapter.place(self.carrier, self.pose(v), mitsuba=mitsuba)

    def canopy(self):
        """The canopy's response from boundary to boundary (the learned boundary network of worklog 140A in its composition), compiled once at the pose where it was loaded."""
        import glass
        from coflo.transport import state_matrix
        from coflo.transport.domain_factor import CompiledDomain
        network = dict(self.P, out=os.path.relpath(PARTS / "spaceship_glass", scenes.ROOT))
        path, operators = (KEPT if BUDGET == 4096 else self.kept) / "canopy.pt", glass.operators(network, self.adapter, self.carrier)
        if path.is_file():
            kept, out = torch.load(path, map_location="cuda", weights_only=False), []
            for d, held in zip(operators, kept):
                c, e = object.__new__(CompiledDomain), object.__new__(state_matrix.StateMatrix)
                e.car, e.patches, e.run = d.car, d.patches, state_matrix.Program(Path(state_matrix.__file__).with_suffix(".cu"))
                e.__dict__.update(held)
                c.operator, c.car, c.spec, c.patches, c.ledgers, c.entries = d, d.car, d.spec, d.patches, [], e
                out.append(c)
        else:
            out = [CompiledDomain(d) for d in operators]
            torch.save([{k: v for k, v in vars(c.entries).items() if k not in ("car", "patches", "run")} for c in out], path)
        say("canopy:", [len(d.patches) for d in out], "patches")
        return out

    def learned(self):
        """The generator of COFLO158_GENERATOR (a file of coflo.training.global_training), for renderer(); None without it."""
        file = os.environ.get("COFLO158_GENERATOR")
        return GT.load(file)[0].requires_grad_(False) if file else None

    def renderer(self, model=None, **settings):
        return FirstHitRenderer(self.adapter, self.carrier, self.operators, self.spatial, model, (self.features, self.frame), **dict(dict(paths=int(os.environ.get("COFLO158_PATHS", 1))), **settings))


FINE = 4


def tent(x):
    """[H, W, C] with the scene's pixel filter from an image of FINE x FINE sub-pixels (experiments/coflo155/data.py)."""
    k = torch.arange(-FINE, FINE, device=x.device)
    w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE
        at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k
        v = w * ((at >= 0) & (at < n * FINE))
        x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


def filtered(r, seed, each=16, adapter=None):
    """[H, W, 3] on the host: the held state's image with the scene's pixel filter, by FINE^2 x ``each`` samples a pixel."""
    view = copy.copy(r.adapter if adapter is None else adapter)
    W, H = view.resolution
    view.resolution, out = (W * FINE, H * FINE), 0
    for j in range(each):
        out = out + r.image(1, seed + j, adapter=view, reconstructor=None)[0].float() / each
    return tent(out.view(H * FINE, W * FINE, 3)).double().cpu().numpy()


def references():
    """{frame: image} of the poses that the reference point was measured at (C:/Projects/NRC_Scenes: Mitsuba, 32,768 samples, the scene's pixel filter; path_of(frame), the lamps in the cabin go along)."""
    z = np.load("C:/Projects/NRC_Scenes/Scenes/runs/reference_spaceship.npz")
    return {k: z[f"frame_{k}"].astype(np.float64) for k in (0, 16, 32)}


def errors(x, y):
    """The numbers of the reference point (C:/Projects/NRC_Scenes/Scenes/scores.py)."""
    if "C:/Projects/NRC_Scenes/Scenes" not in sys.path:
        sys.path.append("C:/Projects/NRC_Scenes/Scenes")
    import scores
    return scores.errors(x, y)
