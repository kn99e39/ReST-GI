"""Lego scene of WL144: training of its learned parts and evaluation of its states.

    python lego_run.py kernel   PROTOCOL           learned medium kernel (atom-level) of the yellow parts
    python lego_run.py boundary PROTOCOL           learned glass boundary response (index 1.46, alpha 0.64)
    python lego_run.py records  PROTOCOL [--count N]    training records (all, or the first N) and the validation record
    python lego_run.py train    PROTOCOL [--probe N]    Global generator on the records (N: the first N steps, discarded)
    python lego_run.py state    PROTOCOL --half H --arm learned|physical    states read by the camera, with controls
    python lego_run.py score    PROTOCOL           rows against the light-traced states and the volpath reference

Arms: ``learned`` uses the WL139 diffuse family compiler, the trained medium kernel and the trained glass boundary;
``physical`` (a labelled control) replaces the medium and glass responses by sampled physical ones inside the same
composition. The diffuse operator is the same in both.

A protocol with a "layout" (a file that holds WL140's layout rule) keeps the diffuse patches on the lattices of that rule; the
boundary patches of the medium and the glass stay on the reference lattices. Without it every patch does.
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

    def domains(self, arm, out):
        from coflo.geometry.convex import Rigid
        from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net
        from coflo.training import medium_training as MT
        from coflo.transport.domain import DielectricOperator
        from coflo.transport.medium import medium_operator
        doms, m = [], self.adapter.medium
        if arm == "learned":
            kernel, _ = MT.load(out / "medium_kernel.pt")
            doms.append(medium_operator(self.car, self.spec(m["shape_id"]), kernel, np.eye(4), list(m["sigma"])))
            net = load_boundary_net(out / "glass_boundary.pt", rough=True, device="cuda")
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


def record_path(out, i):
    return out / "records" / ("validation.pt" if i is None else f"train_{i}.pt")


def build_records(L, out, count=None):
    """The scene has one configuration, so its records differ only in their packets: a few records of many launches are
    built once and reused. Existing files are kept (the build resumes)."""
    from coflo.training import global_training as GT
    P, T, car = L.P, L.P["training"], L.car
    ops, frame, border = L.ops, frame_of(car), L.border
    (out / "records").mkdir(exist_ok=True)
    jobs = [(i, T["launches"], T["record_seed"] + 1000 * i) for i in range(T["records"])][:count]
    for i, launches, seed in jobs + [(None, T["validation_launches"], T["validation_seed"])]:
        path = record_path(out, i)
        if path.exists():
            continue
        t = time.time()
        kw = dict(launches=launches, count=T["packets"], seed=seed, relation_rays=P["relation_rays"], boundary=border, floor=T["floor"])
        if L.layout is None:
            d = GT.build_record(L.adapter, car, L.group_scale, ops, P["depth"], frame, **kw)
        else:
            d = GT.portable(GT.build_layout_record(L.adapter, car, L.group_scale, ops, P["depth"], frame, L.layout, **kw))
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
    incident state (global_training.build_record boundary). The checkpoint with the lowest validation loss is kept."""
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
    paths = [record_path(out, i) for i in range(T["records"])]
    src = GT.FileRecords([p for p in paths if p.exists()] if probe else paths, L.layout)
    vsrc = GT.FileRecords([record_path(out, None)], L.layout)
    torch.manual_seed(T["seed"])                                # the generator's initial weights
    model, last = GlobalGenerator().cuda(), out / ("probe_last.ckpt" if probe else "generator_last.ckpt")
    meta = dict(protocol=P["name"], depth=P["depth"], frame=frame, patches=car.NP, floor=T["floor"])
    best = dict(loss=float("inf"), step=0)

    def validate(m, step):
        t = time.time()
        GT.release_device_memory()
        e = GT.evaluate(m, vsrc.load(0, 0), ops)
        GT.release_device_memory()
        log(dict(e, event="validation", step=step, seconds=time.time() - t, peak_gb=torch.cuda.max_memory_allocated() / 1e9))
        if e["loss"] < best["loss"] and not probe:
            best.update(loss=e["loss"], step=step)
            GT.save(m, out / "generator.pt", dict(meta, step=step, validation_loss=e["loss"]))

    kw = dict(steps=T["steps"], seed=T["seed"], chunk=T["chunk"], steps_per_record=T["steps_per_record"], lr=T["lr"],
              lr_final=T["lr_final"], warmup=T["warmup"], clip=T["clip"], log=log)
    t = time.time()
    if probe:                                                   # the first steps of the full schedule
        GT.train(model, src, ops, checkpoint=last, checkpoint_every=min(500, probe), on_checkpoint=validate,
                 stop_after_checkpoint=lambda step: step >= probe, **kw)
        return log(dict(event="probe", steps=probe, seconds=time.time() - t))
    GT.train(model, src, ops, checkpoint=last, checkpoint_every=T["validation_every"], meta=meta, on_checkpoint=validate,
             checkpoint_state=lambda: dict(best), resume=last.exists(), on_resume=best.update, **kw)
    GT.save(model, out / "generator_final.pt", dict(meta, step=T["steps"]))
    log(dict(event="done", seconds=time.time() - t, selected=best))


def run_state(L, arm, half, out):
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
    doms = L.domains(arm, out)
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
    if arm == "learned" and (out / "generator.pt").exists():
        from coflo.training import global_training as GT
        from coflo.training.global_training import patch_response_features
        from coflo.transport.compose import coflo_response
        from coflo.transport.generator import PatchGeometry
        from coflo.transport.relations import form_factors
        gen, meta = GT.load(out / "generator.pt")
        F, open_fraction = form_factors(a, car, P["relation_rays"], seed + 1)
        geo = PatchGeometry(car, F, open_fraction, patch_response_features(car, L.group_scale, ops), meta["frame"])
        times["production_steps"] = coflo_response(a, car, ops, spatial, lambda name, f: imgs.__setitem__(f"prod_{name}", image(cam.read(rec, f))),
                                                   **kw, seed=seed + 60, generator=gen, geometry=geo, medium=doms, layout=L.layout)
        lap("production")
    release_device_memory()
    for name in ("Y2", "Yh"):
        f = {name: L.outgoing()}
        probe_states(a, car, f, P["depth"], P["packets"], P["launches"], seed + 900)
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
    refs = [np.load(out / f"R0_h{h}.npz")["R"].reshape(P["resolution"], P["resolution"], 3).astype(np.float64) for h in range(2)]
    result = {}
    for arm in ("physical", "learned"):
        if not all((out / f"{arm}_h{h}.npz").exists() for h in range(2)):
            continue
        z = [np.load(out / f"{arm}_h{h}.npz") for h in range(2)]
        parts = json.loads((out / f"{arm}_h0.json").read_text(encoding="utf8"))["parts"]
        on = (z[0]["part"] < len(parts)) & (z[1]["part"] < len(parts))
        total = [x["EMIT"] + x["L1"] + x["L2"] + x["b2"] + x["b3p"] for x in z]
        traced = [x["EMIT"] + x["L1"] + x["L2"] + x["phys_Y2"] + x["phys_Yh"] for x in z]
        rows = [("state b2", [x["b2"] for x in z], [x["phys_Y2"] for x in z], on),
                ("state n>=3 orders", [x["b3p"] for x in z], [x["phys_Yh"] for x in z], on),
                ("camera total", total, refs, on), ("control: light-traced states, total", traced, refs, on)]
        if "prod_single" in z[0].files:
            tail = [x["prod_learned"] + x["prod_explicit"] for x in z]
            rows += [("production: n>=3 orders", tail, [x["phys_Yh"] for x in z], on),
                     ("production: camera total", [x["EMIT"] + x["L1"] + x["L2"] + x["prod_single"] + y for x, y in zip(z, tail)], refs, on)]
        rows += [(f"camera total, {p}", total, refs, on & (z[0]["part"] == k)) for k, p in enumerate(parts)]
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
    ap.add_argument("command", choices=("kernel", "boundary", "records", "train", "state", "score"))
    ap.add_argument("protocol")
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--arm", default="learned", choices=("learned", "physical"))
    ap.add_argument("--probe", type=int, default=None)
    ap.add_argument("--count", type=int, default=None)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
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
            build_records(L, out, a.count)
        elif a.command == "train":
            train_global(L, out, a.probe)
        else:
            run_state(L, a.arm, a.half, out)
    sys.stdout.flush()
    os._exit(0)                 # Dr.Jit's shutdown can fault after the results are written


if __name__ == "__main__":
    main()
