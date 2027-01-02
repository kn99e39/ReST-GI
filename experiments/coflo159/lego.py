"""lego.py: WL159: the Lego scene of worklog 144 (yellow parts that scatter light inside, two parts of rough glass that absorbs, an area light; 512 x 512, box filter) for the first-hit renderer: scene, carrier, responses, medium, glass, and the
motion that the NRC reference point was measured with (C:/Projects/NRC_Scenes): the model rises by 0.15 and turns by 30 degrees about the upright axis, path_of of experiments/coflo150; its base stands.

The glass's boundary network is that of worklog 140A (COFLO159_PARTS). The carrier is cut by the partition in force (specs.py, charts.py; worklog 141B), the medium's node kernel is made for it (kernel.py). COFLO159_KEPT: where these and the compiled responses are kept."""
import json, math, os, sys, time
from pathlib import Path
import coflo                                                            # noqa: F401  (first)
import mitsuba as mi
import numpy as np
import torch
mi.set_variant("cuda_ad_rgb")
import drjit as dr                                                      # noqa: E402
dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                        # wrong float32 sums on the RTX 5080 (worklog 144, 4.9)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("COFLO159_DEVICE", .75)))
HERE = Path(__file__).resolve().parent
os.environ.setdefault("COFLO144_LEGO", "C:/Projects/ReST-GI/results/coflo144/lego")
sys.path[:0] = [str(HERE.parent / "coflo144")]
import lego_scene                                                       # noqa: E402
from coflo.geometry.atlas import AtlasOptions                           # noqa: E402
from coflo.geometry.convex import Rigid                                 # noqa: E402
from coflo.materials.dielectric import LearnK, load_boundary_net        # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups                    # noqa: E402
from coflo.physical.optical_scene import OpticalSceneAdapter            # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.training import medium_training as MT                        # noqa: E402
from coflo.transport import state_matrix                                # noqa: E402
from coflo.transport.domain import DielectricOperator                   # noqa: E402
from coflo.transport.domain_factor import CompiledDomain                # noqa: E402
from coflo.transport.medium import medium_operator                      # noqa: E402
from coflo.transport.medium_factor import compiled_medium               # noqa: E402
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights     # noqa: E402

PARTS = Path(os.environ.get("COFLO159_PARTS", "C:/Projects/ReST-GI_wt144/results/coflo140a/lego"))
KEPT = Path(os.environ.get("COFLO159_KEPT", "C:/Projects/ReST-GI/results/lego/kept_141b"))
STAND = ("light", "sand", "brown", "light_brown")
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, f"| torch {torch.cuda.memory_allocated() / 1e9:.1f} now, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB at most", flush=True)


def _options(seen=True, part=None):
    """As AtomMediumOperator.response_options, without the operator."""
    terms = ("scattered", "ballistic")
    return dict(terms=terms if part is None else tuple(t for t in terms if (t == "ballistic") == (part == "continued")))


def path_of(k, frames=48):
    return [.5 + .5 * math.sin(2 * math.pi * (k / frames + p)) for p in (0., .25)]


def kept_carrier(specs):
    """The carrier of the specs from the charts of charts.py, which takes them minutes: the partition in force (worklog 141B). Kept as COFLO159_KEPT/carrier.pt. (The carrier of worklog 144, whose borders followed mesh edges, is not read any more.)"""
    from coflo.geometry import mesh_columns, surfaces
    path = KEPT / "carrier.pt"
    if path.is_file():
        car = torch.load(path, map_location="cuda", weights_only=False)
        car.world[:] = [tuple(x.cpu() for x in pose) for pose in car.world]             # (the poses live on the host, also when the file was read to the device)
        car._matrices = surfaces._OnDevice(car.world, car.device)
        return car
    made, kept = surfaces.AtlasChart, {}
    for k, x in enumerate(specs):
        c = torch.load(KEPT / f"charts/chart_{k}.pt", map_location="cuda", weights_only=False); c.device, c.elements = "cuda", 1 << 22
        if c.triangles != len(x.mesh.faces) or c.patch_size != x.patch_size: raise SystemExit(f"{x.shape_id}: another mesh's chart")
        kept[id(x.mesh)] = mesh_columns.ColumnAtlas.index(c, 256) or c

    class Kind(type):
        def __instancecheck__(cls, x):
            return isinstance(x, made)

    class Kept(metaclass=Kind):
        def __new__(cls, mesh, *a, **k):
            return kept[id(mesh)]
    surfaces.AtlasChart = Kept
    try:
        car = surfaces.SurfaceCarrier(specs, device="cuda")
    finally:
        surfaces.AtlasChart = made
    torch.save(car, path)
    return car


class Lego:
    def __init__(self, size=512):
        self.scene, media, glass = lego_scene.build(mi, .05, size)
        self.adapter = a = OpticalSceneAdapter(self.scene, .2, media=media, dielectrics=glass, mesh=dict(partition="atlas", atlas=AtlasOptions(min_fraction=.02)))
        say("scene of", len(self.scene.shapes()), "shapes")
        self.carrier = car = kept_carrier(a.specs)
        self.groups, names = MaterialGroups(a, car), [s.shape_id for s in car.specs]
        self.domains = torch.tensor([n in a.boundaries for n in names], device="cuda")
        self.spec = {n: k for k, n in enumerate(names)}
        self.moving = [s.id() for s in self.scene.shapes() if s.id() not in STAND]
        say(car.NP, "patches on", len(names), "surfaces:", {n: int((car.patch_surface == k).sum()) for n, k in self.spec.items()}, "bins", car.NB)

    def compile(self, per_node=1024, seed=7):
        """The responses of the materials (the scene's own BSDFs), kept."""
        car, self.operators = self.carrier, {}
        KEPT.mkdir(parents=True, exist_ok=True)
        clear, reps = set(self.groups.of_spec[self.domains].tolist()), self.groups.representatives(per_group=16, seed=seed)
        for g in sorted(k for k in reps if k not in clear):
            path = KEPT / f"material_{g}_{per_node}_{seed}.pt"
            if path.is_file():
                d = torch.load(path, map_location="cuda", weights_only=False)
                if d["bsdf"] != self.groups.info[g]["text"] or not float(d["spectrum"].abs().sum()) > 0: raise SystemExit(f"{path} is the response of another material, or of none")
                op = object.__new__(RotationOperator); op.nz, op.nphi, op.shape, op.spectrum = car.nz, car.nphi, d["shape"], d["spectrum"]; self.operators[g] = op
                continue
            for p, q, scale in reps[g]:                                                     # (a patch that shows the back of a one-sided material answers nothing: the next one then)
                K = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(self.adapter, car, p, q, scale, seed=seed + g)], per_node, seed=seed + 31 * g)
                self.operators[g] = op = RotationOperator(K, car.nz, car.nphi)
                if float(op.spectrum.abs().sum()) > 0: break
                say(f"material {g}: patch {p} answers nothing")
            else:
                raise SystemExit(f"material {g}: none of {len(reps[g])} patches answers any light")
            torch.save(dict(shape=op.shape, spectrum=op.spectrum, bsdf=self.groups.info[g]["text"]), path); del K

        def group_scale(patch, q):
            group, scale = self.groups.group_scale(patch, q)
            return torch.where(self.domains[car.patch_surface[patch]], torch.full_like(group, -1), group), scale
        group_scale.at_hit = self.groups.at_hit
        self.spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=seed + 1)
        say("responses of", len(self.operators), "materials")
        return self

    def medium(self, node_kernel=None):
        """Compile the yellow parts' response, or load the frozen response for this carrier."""
        path, m = KEPT / "medium.pt", self.adapter.medium
        if node_kernel is not None:
            op = medium_operator(self.carrier, self.spec[m["shape_id"]], node_kernel, np.eye(4), list(m["sigma"]))
            out = compiled_medium(op, self.adapter)
            # The renderer uses the compiled matrices. Drop the fit, like the kept response does.
            out.response_options, out.operator = _options, None
        elif path.is_file():
            out = torch.load(path, map_location="cuda", weights_only=False)
            out.car, out.patches = self.carrier, torch.nonzero(self.carrier.patch_surface == out.spec)[:, 0]
            from coflo.physical.cuda_kernel import Program
            from coflo.transport import lobes, medium_nodes
            out.response_options = _options
            out.program, out.form.run = Program(Path(medium_nodes.__file__).with_suffix(".cu")), lobes.program(self.carrier.nphi)
        else:
            t, op = time.time(), medium_operator(self.carrier, self.spec[m["shape_id"]], MT.load(KEPT / "medium_kernel.pt")[0], np.eye(4), list(m["sigma"]))
            out = compiled_medium(op, self.adapter)
            held, out.operator = {k: out.__dict__.pop(k) for k in ("operator", "car", "program", "patches", "response_options")}, None
            run, out.form.run = out.form.run, None
            torch.save(out, path); out.__dict__.update(held, operator=None); out.form.run = run
            say(f"medium compiled in {time.time() - t:.0f} s")
        say(f"medium: {out.form.numbers} numbers in, {out.form.leaving} out, {out.entries[0] / 1e6:.1f} + {out.entries[1] / 1e6:.1f} M entries, {100 * out.crossing:.2f} % cross it, {out.nbytes() / 1e6:.0f} MB")
        return out

    def glass(self):
        """The two glass parts' responses from boundary to boundary (the learned boundary network of worklog 144 in its composition), compiled once."""
        net, out = load_boundary_net(PARTS / "glass_boundary.pt", rough=True, device="cuda"), []
        for d in self.adapter.dielectrics:
            dom = self.adapter.domain(d["shape_id"]); op = DielectricOperator(self.carrier, self.spec[d["shape_id"]], dom, Rigid(device="cuda"), LearnK(dom, net), max_internal_hits=32)
            path = KEPT / f"{d['shape_id']}.pt"
            if path.is_file():
                c, e = object.__new__(CompiledDomain), object.__new__(state_matrix.StateMatrix)
                e.car, e.patches, e.run = op.car, op.patches, state_matrix.Program(Path(state_matrix.__file__).with_suffix(".cu")); e.__dict__.update(torch.load(path, map_location="cuda", weights_only=False))
                c.operator, c.car, c.spec, c.patches, c.ledgers, c.entries = op, op.car, op.spec, op.patches, [], e
            else:
                c = CompiledDomain(op); torch.save({k: v for k, v in vars(c.entries).items() if k not in ("car", "patches", "run")}, path)
            out.append(c)
        say("glass:", [len(c.patches) for c in out], "patches", [f"{c.nbytes() / 1e6:.0f} MB" for c in out])
        return out

    def lean(self):
        """Once a renderer is there: the tables by which the charts themselves look up a place go to the host (1.1 GB). The kernels have them in tables of their own (coflo.geometry.mesh_address), and the state did not fit
        the 12 GB that a run may take on the RTX 5080 beside both. Who should ask a chart again stops with an error."""
        for chart, *_ in self.carrier._charts.values():
            for name in ("x_pos", "x_piece", "x_key", "x_B1", "x_B0"):
                if torch.is_tensor(getattr(chart, name, None)): setattr(chart, name, getattr(chart, name).cpu())
        torch.cuda.empty_cache(); say("lean")

    def pose(self, v):
        """{shape id: [4, 4]} at the two numbers of path_of."""
        a = math.radians(30. * v[1]); M = np.eye(4); M[:2, :2], M[2, 3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], .15 * v[0]
        return {n: M for n in self.moving}

    def place(self, v, mitsuba=False):
        self.adapter.place(self.carrier, self.pose(v), mitsuba=mitsuba)

    def renderer(self, model=None, medium=(), **settings):
        """The scene for kernels and the camera's tables first: making those takes room that is gone later (three million triangles)."""
        from coflo.geometry.hit_address import hit_address
        from coflo.physical.scene_kernel import KernelScene, supported
        ok, why = supported(self.adapter)
        if not ok: raise SystemExit(why)
        kernels = KernelScene(self.adapter, self.carrier); hit_address(kernels, self.carrier); torch.cuda.empty_cache()
        return FirstHitRenderer(self.adapter, self.carrier, self.operators, self.spatial, model, (None, None), medium=list(medium), **dict(dict(tracer=kernels), **settings))


def references():
    """{frame: image} of the poses that the reference point was measured at (Mitsuba's volpathmis)."""
    return {k: np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_lego_{k}.npz")[f"frame_{k}"].astype(np.float64) for k in (0, 16, 32)}


if __name__ == "__main__":
    s = Lego().compile(); parts = [s.medium(), *s.glass()]
    say("ready"); os._exit(0)
