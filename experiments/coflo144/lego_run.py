"""Lego scene of WL144: training of its learned parts and evaluation of its states.

    python lego_run.py kernel   PROTOCOL           learned medium kernel (atom-level) of the yellow parts
    python lego_run.py boundary PROTOCOL           learned glass boundary response (index 1.46, alpha 0.64)
    python lego_run.py records  PROTOCOL [--count N]    training records (all, or the first N) and the validation record
    python lego_run.py train    PROTOCOL [--probe N]    Global generator on the records (N: the first N steps, discarded)
    python lego_run.py evaluate PROTOCOL --generators NAME=CHECKPOINT [...]    what generators have learned, free of noise
    python lego_run.py state    PROTOCOL --half H --arm learned|physical    states read by the camera, with controls; with --generators
                                                       the production path of each of them (parts prod_*@NAME) instead of the folder's own
    python lego_run.py score    PROTOCOL           rows against the light-traced states and the volpath reference

Arms: ``learned`` uses the WL139 diffuse family compiler, the trained medium kernel and the trained glass boundary;
``physical`` (a labelled control) replaces the medium and glass responses by sampled physical ones inside the same
composition. The diffuse operator is the same in both.

A protocol with a "layout" (a file that holds WL140's layout rule) keeps the diffuse patches on the lattices of that rule; the
boundary patches of the medium and the glass stay on the reference lattices. Without it every patch does.

A protocol with a "base" holds only what differs from that file (top-level entries, and single settings of "training"). "parts" names
the folder with what a training of the Global generator leaves alone, its records, the medium kernel, the glass boundary and the
path-traced reference; without it that is the protocol's own folder. "records" names another folder for the records, "geometry" the records of
another protocol whose patch geometry (25 minutes of rays) they take over.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("COFLO144_DATA", ROOT))          # checkout that holds results/ (WL139 Phase C files)
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "experiments/ecro_d01b")]
DT = torch.float64
UNIT = .5                                                    # descriptor of the compiled diffuse response


def protocol(path):
    P = json.loads(Path(path).read_text(encoding="utf8"))
    if "base" in P:
        base = protocol(Path(path).parent / P["base"])
        P = {**base, **P, "training": {**base.get("training", {}), **P.get("training", {})}}
    return P


def parts(P):
    return DATA / P.get("parts", P["out"])


def mesh_options(P):
    """SurfaceSpec fields of the protocol's "mesh" block: partition ("atlas" when absent) and the atlas rules."""
    from coflo.geometry.atlas import AtlasOptions
    m = dict(P.get("mesh") or {})
    if m.get("atlas"):
        m["atlas"] = AtlasOptions(**m["atlas"])
    return m


def carrier(specs):
    """The accelerated carrier of the specs. An atlas takes minutes to build on these meshes, so a finished carrier is
    kept under DATA/results/coflo144/carriers, named by everything it is built from: the geometry code and the specs."""
    from coflo.geometry import atlas, lines, mesh, mesh_columns, surfaces
    h = hashlib.sha256()
    for module in (atlas, lines, mesh, mesh_columns, surfaces):
        h.update(Path(module.__file__).read_bytes())
    for s in specs:
        h.update(repr((s.shape_id, s.kind, s.to_world, s.patch_size, s.two_sided, s.chart, s.frame, s.sweep, s.partition, s.atlas)).encode())
        for x in (s.mesh.vertices, s.mesh.faces, s.mesh.normals, s.mesh.uv) if s.kind == "mesh" else ():
            h.update(b"-" if x is None else np.ascontiguousarray(x).tobytes())
    path = DATA / "results/coflo144/carriers" / f"{h.hexdigest()[:24]}.pt"
    if path.exists():
        return torch.load(path, map_location="cuda", weights_only=False)
    car = mesh_columns.accelerate(surfaces.SurfaceCarrier(specs, device="cuda"))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(car, part)
    part.replace(path)
    return car


class Lego:
    """Scene, adapter, carrier, groups and learned parts of one protocol."""

    def __init__(self, P):
        import mitsuba as mi
        if mi.variant() != "cuda_ad_rgb":
            mi.set_variant("cuda_ad_rgb")
        import lego_scene
        from coflo.physical.optical_scene import OpticalSceneAdapter
        self.P = P
        self.scene, media, glass = lego_scene.build(mi, P["medium_scale"], P["resolution"])
        self.adapter = OpticalSceneAdapter(self.scene, P["patch_size"], media=media, dielectrics=glass, sizes=P.get("sizes"),
                                           mesh=mesh_options(P))
        self.car = carrier(self.adapter.specs)
        self.optical = {self.adapter.medium["shape_id"], *(d["shape_id"] for d in self.adapter.dielectrics)}
        shapes = {s.id(): s for s in self.scene.shapes()}
        colour = []
        for s in self.adapter.specs:
            keys = [k for k in mi.traverse(shapes[s.shape_id].bsdf()).keys() if k.endswith("reflectance.value")]
            colour.append([0.] * 3 if s.shape_id in self.optical else
                          np.array(mi.traverse(shapes[s.shape_id].bsdf())[keys[0]], np.float64).reshape(-1)[:3].tolist())
        self.scale = torch.tensor(colour, dtype=DT, device="cuda")[self.car.patch_surface] / UNIT
        names = [s.shape_id in self.optical for s in self.adapter.specs]
        self.group = torch.where(torch.tensor(names, device="cuda")[self.car.patch_surface], -1, 0)
        self.border = torch.nonzero(self.group < 0)[:, 0]
        self.layout, self.nodes = None, None                    # decided with the operators
        self.ops = self.operators()

    def group_scale(self, patch, q):
        return self.group[patch], self.scale[patch]

    def spec(self, name):
        return next(i for i, s in enumerate(self.adapter.specs) if s.shape_id == name)

    def operators(self):
        """The WL139 Phase C diffuse compiler at reflectance UNIT; a patch's colour enters through its scale."""
        from coflo.materials import compiler as C
        from coflo.materials.er import ERResponse
        from coflo.physical.response_sampling import point_response
        from coflo.transport.operator import AngularCompiler
        compiler, family, _ = C.load(DATA / "results/coflo139/phase_c/diffuse_compiler.pt")
        state = compiler.states(family, np.asarray([[UNIT] * 3]))[0]
        patch = int(torch.nonzero(self.car.patch_surface == self.spec("sand"))[0, 0])
        r = point_response(self.adapter, self.car, patch, [.5] * 4, [1.] * 3, seed=17,
                           bind=lambda si, active: ERResponse(state, arm=family.arm))
        compiled = lambda a, b, per, seed: AngularCompiler(self.car.nz, self.car.nphi, a, b).compile([r], per, seed=seed)
        ops = {0: compiled(7, 11, self.P["operator_per_node"], 1440)}
        if self.P.get("layout"):
            from coflo.transport.layout import StateLayout, choose_angular
            rule = json.loads((HERE / self.P["layout"]).read_text(encoding="utf8"))["layout_rule"]
            K = [compiled(7, 11, rule["per_node"], rule["seed"] + k) for k in range(2)]
            self.nodes, table = choose_angular(self.car, *K, 7, 11, rule["tolerance"], tuple(rule["ladder_in"]), tuple(rule["ladder_out"]))
            self.layout = StateLayout.from_groups(self.car, [(0, torch.nonzero(self.group == 0)[:, 0])], {0: self.nodes},
                                                  patch_size=self.P["patch_size"], fixed=self.border, rule=rule)
            ops[(0, *self.nodes)] = compiled(*self.nodes, rule["per_node"], rule["seed"] + 2)
            print("layout", self.nodes, {k: round(v, 5) for k, v in table.items()}, "GB in / out", [round(x / 1e9, 2) for x in self.layout.nbytes()], flush=True)
            del K
            torch.cuda.empty_cache()
        return ops

    def spatial(self, per_node, seed):
        from coflo.transport.operator import LayoutSpatial, SpatialWeights
        if self.layout is None:
            return SpatialWeights(self.car, 7, 5, self.group_scale, per_node=per_node, seed=seed)
        return LayoutSpatial(self.layout, self.group_scale, per_node=per_node, seed=seed)

    def outgoing(self):
        from coflo.transport.field import FunctionalField
        return FunctionalField(self.car, 5, 11) if self.layout is None else self.layout.outgoing_field()

    def domains(self, arm):
        from coflo.geometry.convex import Rigid
        from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net
        from coflo.training import medium_training as MT
        from coflo.transport.domain import DielectricOperator
        from coflo.transport.medium import medium_operator
        doms, m = [], self.adapter.medium
        if arm == "learned":
            kernel, _ = MT.load(parts(self.P) / "medium_kernel.pt")
            doms.append(medium_operator(self.car, self.spec(m["shape_id"]), kernel, np.eye(4), list(m["sigma"])))
            net = load_boundary_net(parts(self.P) / "glass_boundary.pt", rough=True, device="cuda")
        else:
            doms.append(PhysicalMedium(self.car, self.spec(m["shape_id"])))
        for d in self.adapter.dielectrics:
            dom = self.adapter.domain(d["shape_id"])
            doms.append(DielectricOperator(self.car, self.spec(d["shape_id"]), dom, Rigid(device="cuda"),
                                           LearnK(dom, net) if arm == "learned" else PhysK(dom), max_internal_hits=32))
        return doms


class PhysicalMedium:
    """Control: the medium walk applied to atoms drawn from the incident state, as the learned kernel is."""
    interface = "state"

    def __init__(self, carrier, spec):
        self.car, self.spec = carrier, spec
        self.patches = torch.nonzero(carrier.patch_surface == spec)[:, 0]

    def __call__(self, incident, out, *, adapter, launches, packets, seed):
        import mitsuba as mi
        from coflo.physical.interop import index_torch, release_device_memory, rng, to_dr3, to_torch3, to_torch_rgb
        from coflo.physical.tracing import medium_walk
        car, local = self.car, incident.compact(self.patches)
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        for k in range(launches):
            patch, bins, q, flux = local.draw(packets, gen)
            if len(patch) == 0:
                break
            point, _, w = car.rays(self.patches[patch], bins, q)
            exits = {"measure": False}
            p, d, b, _ = medium_walk(adapter, to_dr3(point, mi.Point3f), to_dr3(-w), rng(len(point), seed * 31 + k), mi.Bool(True), exits)
            weight = to_torch_rgb(b)
            on = torch.nonzero(weight.sum(1) > 0)[:, 0]
            p, d, prim = to_torch3(p), to_torch3(d), index_torch(exits["prim"])
            for c0 in range(0, len(on), 1 << 20):
                sel = on[c0:c0 + (1 << 20)]
                surface = torch.full((len(sel),), self.spec, dtype=torch.long, device="cuda")
                pa, ba, qa, _ = car.address(surface, p[sel], d[sel], prim[sel])
                out.add(pa, ba, qa, flux[sel].to(DT) * weight[sel] / launches)
        release_device_memory()
        return out


def train_kernel(L, out):
    from coflo.training import medium_training as MT
    T, log = L.P["kernel"], []
    name = L.adapter.medium["shape_id"]
    t = time.time()
    k = MT.train_node_kernel(L.adapter, L.car, L.spec(name), log=log.append, **T)
    MT.save(k, out / "medium_kernel.pt", dict(protocol=L.P["name"], settings=T, patches=L.car.NP, seconds=time.time() - t))
    (out / "medium_kernel.json").write_text(json.dumps(dict(settings=T, entries=len(k.column), seconds=time.time() - t)), encoding="utf8")


def train_boundary(P, out):
    import lego_scene
    from coflo.materials.boundary_training import train_boundary as fit
    net, info = fit(True, device="cuda", ior=lego_scene.IOR, roughness=lego_scene.ALPHA, log=print, **P["boundary"])
    torch.save(net.state_dict(), out / "glass_boundary.pt")
    (out / "glass_boundary.json").write_text(json.dumps(info, default=str), encoding="utf8")


def frame_of(car):
    n = car.NP
    pts = car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"),
                   torch.full((n, 4), .5, dtype=DT, device="cuda"))[0]
    lo, hi = pts.min(0).values, pts.max(0).values
    return ((lo + hi) / 2).tolist(), float((hi - lo).max() / 2)


def records_folder(P):
    """Where the records of a protocol lie: the folder its entry "records" names, otherwise "records" beside its parts."""
    return DATA / P["records"] if "records" in P else parts(P) / "records"


def record_path(P, i):
    """i: number of a training record, None for the validation record, "evaluation" for the one that only run_evaluate reads."""
    name = {None: "validation", "evaluation": f"evaluation_{P['training'].get('evaluation_seed')}"}.get(i, f"train_{i}")
    return records_folder(P) / f"{name}.pt"


def geometry_folder(P):
    """The folder of the records whose patch geometry (the fractions between the patches and what their places see) serves the whole protocol: its entry
    "geometry", otherwise its own records."""
    return DATA / P["geometry"] if "geometry" in P else records_folder(P)


def kept_geometry(L):
    """The generator's inputs per patch as the validation record holds them, or None without that record. The scene has one
    configuration; tracing its patch-to-patch fractions again takes 25 minutes on these meshes, three quarters of a record."""
    from coflo.transport.generator import PatchGeometry
    path = geometry_folder(L.P) / "validation.pt"
    if L.layout is None or not path.exists():
        return None
    return PatchGeometry.from_dict(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["geometry"], "cuda")


def kept_reach(L, wanted=True):
    """(what the places of every patch see, carrier) for generators with sight (coflo.transport.cell_relation.places_seen), traced once and kept beside
    the records; None when not wanted."""
    from coflo.transport.cell_relation import places_seen, trace_rays
    if not wanted:
        return None
    path, what = geometry_folder(L.P) / "reach.pt", dict(rays=L.P["relation_rays"], seed=L.P["training"]["validation_seed"] + 900, patches=L.car.NP)
    if not path.exists():
        t = time.time()
        x = places_seen(trace_rays(L.adapter, L.car, what["rays"], what["seed"]), L.car)
        torch.save(dict(what=what, reach=x.cpu()), path.with_suffix(f".{os.getpid()}.tmp"))
        path.with_suffix(f".{os.getpid()}.tmp").replace(path)
        print("what the places see:", round(time.time() - t), "s", flush=True)
    d = torch.load(path, map_location="cuda", weights_only=False)
    if "geometry" in L.P:                                       # another protocol's estimate, from rays of its own seed
        what["seed"] = d["what"]["seed"]
    if d["what"] != what:
        raise SystemExit(f"{path} belongs to another configuration")
    return d["reach"], L.car


def build_records(L, count=None, evaluation=False):
    """The scene has one configuration, so its records differ only in their packets: a few records of many launches are
    built once and reused. Existing files are kept (the build resumes). evaluation: the record that only run_evaluate reads,
    of packets of its own and the geometry of the validation record; its states (5 and 6 GB) are traced into host memory, so that it can be built
    beside another program on the card. A protocol with an entry "geometry" takes that for all its records and traces all of them so. training.population:
    packets of equal light (coflo.physical.tracing.trace_light), a tenth of the noise for the same number of launches (worklog 140A, 5.9)."""
    from coflo.training import global_training as GT
    from coflo.transport.operator import LayoutSpatial
    P, T, car = L.P, L.P["training"], L.car
    ops, frame, border = L.ops, frame_of(car), L.border
    record_path(P, None).parent.mkdir(parents=True, exist_ok=True)
    jobs = [(i, T["launches"], T["record_seed"] + 1000 * i) for i in range(T["records"])][:count]
    jobs.append((None, T["validation_launches"], T["validation_seed"]))
    if evaluation:
        jobs = [("evaluation", T["evaluation_launches"], T["evaluation_seed"])]
    for i, launches, seed in jobs:
        path = record_path(P, i)
        if path.exists():
            continue
        t = time.time()
        kw = dict(launches=launches, count=T["packets"], seed=seed, relation_rays=P["relation_rays"], boundary=border, floor=T["floor"],
                  population=T.get("population"))
        if L.layout is None:
            d = GT.build_record(L.adapter, car, L.group_scale, ops, P["depth"], frame, **kw)
        else:
            alone = i == "evaluation" or "geometry" in P
            geo = kept_geometry(L) if alone else None
            if geo is not None:
                kw["relations"] = geo, LayoutSpatial(L.layout, L.group_scale, per_node=64, seed=seed + 2)
            held, L.layout.storage = L.layout.storage, "host" if alone else L.layout.storage
            try:
                d = GT.portable(GT.build_layout_record(L.adapter, car, L.group_scale, ops, P["depth"], frame, L.layout, **kw))
            finally:
                L.layout.storage = held
        torch.save(d, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        rows = lambda x: (b.to(torch.float32) for block in (x if isinstance(x, list) else [x]) for b in block)
        kept = sum(float(b.sum(dtype=torch.float64)) for b in rows(d["target"])) * d["unit"] / sum(d["info"]["target_total"])
        dark = [sum(int(not b.any()) for b in rows(x)) for x in (d["target"], d["boundary"]["target"])]
        print(json.dumps(dict(record=path.name, seconds=time.time() - t, info=d["info"], unit=d["unit"], flux_kept=kept,
                              dark_patches=dark, boundary_patches=len(border), peak_gb=torch.cuda.max_memory_allocated() / 1e9)), flush=True)
        del d
        GT.release_device_memory()


def train_global(L, out, probe=None):
    """Global generator with the intrinsic responses fixed. Boundaries of the medium and the glass are trained on their
    incident state (global_training.build_record boundary). training.normaliser (default "target", Eq. 20) is what the squared error
    is divided by, in the training and in the validation. The checkpoint with the lowest validation number training.select (default
    "loss") is kept; "bin_l2", the relative L2 of the surface flux per direction bin, does not depend on the normaliser. training.every_patch
    (default false) adds the comparison of all patches per direction bin to every step (global_training.train), training.places (default false)
    with it that per place node of the patches, training.by_light (default false) lets every patch count by its light there, training.shares (default
    null) = [bright, turns] takes the patches with the share `bright` of the light in every step and the others in turn; training.generator (default {}) holds arguments of GlobalGenerator. training.floor may differ from the one the stored records were built with.
    training.stop ends the training after the validation at that step, on the schedule of all steps (a control that is followed that far)."""
    from coflo.training import global_training as GT
    from coflo.transport.generator import GlobalGenerator
    P, T, car = L.P, L.P["training"], L.car
    logf = open(out / ("train_probe.log" if probe else "train.log"), "a", encoding="utf8")

    def log(e):
        line = json.dumps(e, default=str)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ops, frame = L.ops, frame_of(car)
    paths = [record_path(P, i) for i in range(T["records"])]
    reach = kept_reach(L, T.get("generator", {}).get("sight"))
    src = GT.FileRecords([p for p in paths if p.exists()] if probe else paths, L.layout, T["floor"], same=True, reach=reach)
    vsrc = GT.FileRecords([record_path(P, None)], L.layout, T["floor"], reach=reach)
    torch.manual_seed(T["seed"])                                # the generator's initial weights
    model, last = GlobalGenerator(**T.get("generator", {})).cuda(), out / ("probe_last.ckpt" if probe else "generator_last.ckpt")
    meta = dict(protocol=P["name"], depth=P["depth"], frame=frame, patches=car.NP, floor=T["floor"])
    normaliser, select = T.get("normaliser", "target"), T.get("select", "loss")
    every_patch, places, by_light = (bool(T.get(k, False)) for k in ("every_patch", "places", "by_light"))
    best = {select: float("inf"), "step": 0}
    held = vsrc.load(0, 0).keep_on_host()                       # read once, its target waits in host memory
    GT.release_device_memory()

    def validate(m, step):
        t = time.time()
        GT.release_device_memory()
        e = GT.evaluate_bins(m, held, ops, normaliser, places, by_light) if every_patch else GT.evaluate(m, held, ops, normaliser=normaliser)
        GT.release_device_memory()
        log(dict(e, event="validation", step=step, seconds=time.time() - t, peak_gb=torch.cuda.max_memory_allocated() / 1e9))
        if e[select] < best[select] and not probe:
            best.update({select: e[select], "step": step})
            GT.save(m, out / "generator.pt", dict(meta, step=step, **{f"validation_{select}": e[select]}))

    kw = dict(steps=T["steps"], seed=T["seed"], chunk=T["chunk"], steps_per_record=T["steps_per_record"], lr=T["lr"],
              lr_final=T["lr_final"], warmup=T["warmup"], clip=T["clip"], log=log, normaliser=normaliser, every_patch=every_patch, places=places,
              by_light=by_light, shares=T.get("shares"))
    t = time.time()
    if probe:                                                   # the first steps of the full schedule
        GT.train(model, src, ops, checkpoint=last, checkpoint_every=min(500, probe), on_checkpoint=validate,
                 stop_after_checkpoint=lambda step: step >= probe, **kw)
        return log(dict(event="probe", steps=probe, seconds=time.time() - t))
    history = GT.train(model, src, ops, checkpoint=last, checkpoint_every=T["validation_every"], meta=meta, on_checkpoint=validate,
                       checkpoint_state=lambda: dict(best), resume=last.exists(), on_resume=best.update,
                       stop_after_checkpoint=(lambda step: step >= T["stop"]) if T.get("stop") else None, **kw)
    (out / "history.json").write_text(json.dumps(dict(protocol=P["name"], history=history)), encoding="utf8")       # every step; the log has every 100th
    GT.save(model, out / "generator_final.pt", dict(meta, step=history[-1]["step"] + 1))
    log(dict(event="done", seconds=time.time() - t, selected=best))


def run_evaluate(L, out, generators):
    """What generators have learned: S E on the surfaces and E on the boundaries of the medium and the glass against their light-traced
    counterparts, from two records of independent packets (the validation record, which the trainings only select by, and a record
    that nothing else reads), so that the noise of the packets drops out (experiments/coflo140/training_eval.py). Writes
    training_eval.npz (fluxes per patch) and training_eval.json (rows)."""
    sys.path.insert(1, str(ROOT / "experiments/coflo140"))
    from coflo.training import global_training as GT
    from training_eval import GROUPS, bright_patches, error_row, print_row
    build_records(L, evaluation=True)
    car, t = L.car, time.time()
    models = {name: GT.load(path)[0] for name, path in (g.split("=", 1) for g in generators)}
    source = GT.FileRecords([record_path(L.P, None), record_path(L.P, "evaluation")], L.layout, reach=kept_reach(L, any(m.sight for m in models.values())))
    light, traced, halves = {name: [] for name in models}, [], []
    for half in (0, 1):
        record = source.load(half, 0).keep_on_host()
        halves.append(record)
        GT.release_device_memory()
        for name, m in models.items():
            x, y = GT.bin_fluxes(m, record, L.ops)
            light[name].append(x.cpu().numpy())
        traced.append(y.cpu().numpy())
        GT.release_device_memory()
    names = [s.shape_id for s in L.adapter.specs]
    surface = car.patch_surface.cpu().numpy()
    border = np.zeros(car.NP, bool)
    border[L.border.cpu().numpy()] = True
    whole = {"surfaces": ~border, "medium and glass": border}
    y, groups = np.stack(traced), np.random.default_rng(0).integers(0, GROUPS, car.NP)
    rows, bright = {}, bright_patches(y, whole.values())
    nodes = {name: GT.evaluate_nodes(m, *halves, L.ops, apart=torch.as_tensor(bright)) for name, m in models.items()}
    del record, halves
    GT.release_device_memory()
    for name, x in light.items():
        x, state = np.stack(x), {"surfaces": nodes[name], "medium and glass": nodes[name]["boundary"]}
        for part, i in {**whole, **{n: surface == k for k, n in enumerate(names)}}.items():
            rows[f"{name}: {part}"] = error_row(x, y, i, groups, bright if part in whole else None, state.get(part))
            print_row(f"{name}: {part}", rows[f"{name}: {part}"])
    np.savez_compressed(out / "training_eval.npz", traced=y.sum(2), patch_surface=surface, border=border, **{f"light_{n}": np.stack(x).sum(2) for n, x in light.items()})
    (out / "training_eval.json").write_text(json.dumps(dict(protocol=L.P["name"], generators=generators, rows=rows, parts=names, seconds=time.time() - t,
                                                            peak_gb=torch.cuda.max_memory_allocated() / 1e9), indent=1), encoding="utf8")


def run_state(L, arm, half, out, generators=()):
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training.targets import probe_states
    from coflo.transport.compose import _couple, _respond, _source
    P, a, car = L.P, L.adapter, L.car
    seed, t, times = P["seed"] + 100000 * half, time.time(), {}

    def lap(key):
        nonlocal t
        torch.cuda.synchronize()
        times[key], t = round(time.time() - t, 2), time.time()
        print(key, times[key], "s, peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)

    ops, spatial = L.ops, L.spatial(P["spatial_per_node"], seed + 2)
    doms = L.domains(arm)
    lap("setup")
    cam = TransportCamera(a, car, P["camera_spp_per_half"], seed + 77, medium_excursion=True, connect=True)
    base, rec = cam.trace()
    lap("camera")
    n, kw = P["resolution"], dict(launches=P["launches"], packets=P["packets"])
    image = lambda x: x.reshape(n, n, 3).cpu().numpy().astype(np.float32)
    imgs = {k: image(base[k]) for k in ("EMIT", "L1", "L2")}
    respond = lambda e, s: _respond(e, ops, spatial, doms, a, kw["launches"], kw["packets"], s, L.layout)
    b = respond(_source(a, car, P["packets"], P["launches"], seed + 50, doms, L.layout), seed + 51)
    high = 0.
    for k in range(2, P["depth"]):
        e = _couple(a, car, b, P["launches"], P["packets"], seed + 1000 * k, doms, layout=L.layout)
        del b
        b = respond(e, seed + 1000 * k + 1)
        del e
        r = image(cam.read(rec, b))
        if k in (2, 3):
            imgs[f"b{k}"] = r
        high = high + (r if k > 2 else 0.)
        release_device_memory()
    imgs["b3p"] = high
    del b
    lap("states")
    release_device_memory()
    generators = [g.split("=", 1) for g in generators] or [("", out / "generator.pt")]
    if arm == "learned" and Path(generators[0][1]).exists():
        from coflo.training import global_training as GT
        from coflo.training.global_training import patch_response_features
        from coflo.transport.compose import coflo_response
        from coflo.transport.generator import PatchGeometry
        from coflo.transport.relations import form_factors
        geo, frame = kept_geometry(L), frame_of(car)
        if geo is None:
            F, open_fraction = form_factors(a, car, P["relation_rays"], seed + 1)
            geo = PatchGeometry(car, F, open_fraction, patch_response_features(car, L.group_scale, ops), frame)
        lap("patch_fractions")
        for name, path in generators:
            gen, meta = GT.load(path)
            if gen.sight and geo.reach is None:
                geo.with_reach(*kept_reach(L))
            if not np.allclose(np.hstack(meta["frame"]), np.hstack(frame)):
                raise SystemExit(f"{path} was trained in another frame")
            tag = f"@{name}" if name else ""
            times[f"production_steps{tag}"] = coflo_response(
                a, car, ops, spatial, lambda part, f: imgs.__setitem__(f"prod_{part}{tag}", image(cam.read(rec, f))),
                **kw, seed=seed + 60, generator=gen, geometry=geo, medium=doms, layout=L.layout)
            del gen
            release_device_memory()
        del geo
        lap("production")
    release_device_memory()
    for name in ("Y2", "b3", "Yh"):
        f = {name: L.outgoing()}
        probe_states(a, car, f, P["depth"], P["packets"], P.get("probe_launches", P["launches"]), seed + 900)
        imgs[f"phys_{name}"] = image(cam.read(rec, f[name]))
        del f
        release_device_memory()
    lap("light_traced")
    ray, _ = a.rays(5, 1)
    imgs["part"] = np.array(a.shape_index(a.scene.ray_intersect(ray))).astype(np.int32).reshape(n, n)
    np.savez_compressed(out / f"{arm}_h{half}.npz", **imgs)
    (out / f"{arm}_h{half}.json").write_text(json.dumps(dict(protocol=P["name"], arm=arm, half=half, seed=seed, patches=car.NP,
        parts=[s.shape_id for s in a.specs], seconds=times, peak_torch_gb=torch.cuda.max_memory_allocated() / 1e9)), encoding="utf8")


def run_score(P, out):
    import stats_b as SB
    refs = [np.load((DATA / P["reference"] if "reference" in P else parts(P)) / f"R0_h{h}.npz")["R"].reshape(P["resolution"], P["resolution"], 3).astype(np.float64) for h in range(2)]
    result = {}
    for arm in ("physical", "learned"):
        if not all((out / f"{arm}_h{h}.npz").exists() for h in range(2)):
            continue
        z = [np.load(out / f"{arm}_h{h}.npz") for h in range(2)]
        shapes = json.loads((out / f"{arm}_h0.json").read_text(encoding="utf8"))["parts"]
        on = (z[0]["part"] < len(shapes)) & (z[1]["part"] < len(shapes))
        total = [x["EMIT"] + x["L1"] + x["L2"] + x["b2"] + x["b3p"] for x in z]
        traced = [x["EMIT"] + x["L1"] + x["L2"] + x["phys_Y2"] + x["phys_Yh"] for x in z]
        rows = [("state b2", [x["b2"] for x in z], [x["phys_Y2"] for x in z], on),
                ("state n>=3 orders", [x["b3p"] for x in z], [x["phys_Yh"] for x in z], on),
                ("camera total", total, refs, on), ("control: light-traced states, total", traced, refs, on)]
        for tag in sorted(k[len("prod_single"):] for k in z[0].files if k.startswith("prod_single")):
            tail, name = [x[f"prod_learned{tag}"] + x[f"prod_explicit{tag}"] for x in z], f"production{tag}"
            rows += [(f"{name}: n>=3 orders", tail, [x["phys_Yh"] for x in z], on),
                     (f"{name}: without the learned part, n>=3 orders", [x[f"prod_explicit{tag}"] for x in z], [x["phys_Yh"] for x in z], on),
                     (f"{name}: camera total", [x["EMIT"] + x["L1"] + x["L2"] + x[f"prod_single{tag}"] + y for x, y in zip(z, tail)], refs, on)]
            if "phys_b3" in z[0].files:             # what the generator's part stands for; same packets, so b_3 drops out of the difference
                rest = [x["phys_Yh"] - x["phys_b3"] for x in z]
                rows += [(f"{name}: the learned part alone, n>=4", [x[f"prod_learned{tag}"] for x in z], rest, on), (f"{name}: no learned part, n>=4", [0. * r for r in rest], rest, on)]
        rows += [(f"camera total, {p}", total, refs, on & (z[0]["part"] == k)) for k, p in enumerate(shapes)]
        for name, x, r, mask in rows:
            if mask.sum() < 64:
                continue
            st = SB.debiased(x[0], r[0], x[1], r[1], mask)
            ratio = (sum(x)[mask].sum(0) / np.maximum(sum(r)[mask].sum(0), 1e-30)).round(4).tolist()
            result[f"{arm}: {name}"] = dict(eps=float(st["eps"]), se=None if st.get("se") is None else float(st["se"]), n_eff=st.get("n_eff"),
                                            flux_ratio=ratio, pixels=int(mask.sum()),
                                            verdict=SB.three_state(st["eps"], st.get("se"), P["tolerance"], st.get("n_eff"), se_max=P["se_max"]))
            print(f"{arm + ': ' + name:52s} eps {st['eps']:.4f} se {st.get('se') or float('nan'):.4f} ratio {ratio} {result[f'{arm}: {name}']['verdict']}")
    (out / "scores.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("kernel", "boundary", "records", "train", "evaluate", "state", "score"))
    ap.add_argument("protocol")
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--arm", default="learned", choices=("learned", "physical"))
    ap.add_argument("--probe", type=int, default=None)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--generators", nargs="+", default=[])
    a = ap.parse_args()
    P = protocol(a.protocol)
    out = DATA / P["out"]
    out.mkdir(parents=True, exist_ok=True)
    if a.command == "score":
        return run_score(P, out)
    if a.command == "boundary":
        train_boundary(P, out)
    else:
        L = Lego(P)
        print("patches", L.car.NP, flush=True)
        if a.command == "kernel":
            train_kernel(L, out)
        elif a.command == "records":
            build_records(L, a.count)
        elif a.command == "train":
            train_global(L, out, a.probe)
        elif a.command == "evaluate":
            run_evaluate(L, out, a.generators)
        else:
            run_state(L, a.arm, a.half, out, a.generators)
    sys.stdout.flush()
    os._exit(0)                 # Dr.Jit's shutdown can fault after the results are written


if __name__ == "__main__":
    main()
