"""WL139 Stage 2 Phase D: confirmatory runs of the canonical CoFLO framework (protocol_phase_d.json).

  reference <view>         R0: independent physical camera reference, two halves (view = fixture[@B])
  group <group>            CoFLO arms of one fixture family: every configuration, camera pose and edit of the group
  sequence <sequence>      I6 sequence-resolved transport, learned operators against the physical sequence
  dielectric               I5 S128 in the shared framework: learned / physical / uninformed boundary split
  requalify                I5 Stage 1 bitwise requalification (requalify_i5.py)
  accounting               parameter counts, training times, state sizes

Every step writes into the protocol's out directory and skips work whose output exists (resumable chain).
Learned components come from Phase C (results/coflo139/phase_c) and are never changed here.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import mitsuba as mi                                    # noqa: E402

mi.set_variant("cuda_ad_rgb")
import drjit as dr                                      # noqa: E402
import fixtures                                         # noqa: E402
import phase_c as PC                                    # noqa: E402
import physical as PHY                                  # noqa: E402
import scenes_b                                         # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier      # noqa: E402
from coflo.physical.interop import release_device_memory  # noqa: E402
from coflo.rendering.transport_camera import TransportCamera  # noqa: E402
from coflo.training import global_training as GT        # noqa: E402
from coflo.training.targets import probe_states         # noqa: E402
from coflo.transport.compose import _couple, _respond, _source, explicit_orders  # noqa: E402
from coflo.transport.field import FunctionalField       # noqa: E402
from coflo.transport.generator import PatchGeometry     # noqa: E402
from coflo.transport.operator import SpatialWeights, apply_response  # noqa: E402
from coflo.transport.relations import form_factors      # noqa: E402
from coflo.transport.scene_state import SceneState, module_hash, tensor_hash  # noqa: E402

P = json.loads((HERE / "protocol_phase_d.json").read_text(encoding="utf8"))
if os.environ.get("COFLO139_D_DEV"):           # development smoke only: {"out": ..., "scale": {...}} overrides
    _dev = json.loads(Path(os.environ["COFLO139_D_DEV"]).read_text(encoding="utf8"))
    P["out"] = _dev["out"]
    P["scale"].update(_dev.get("scale", {}))
    P["groups"].update(_dev.get("groups", {}))
    P["sequences"].update(_dev.get("sequences", {}))
OUT = ROOT / P["out"]
PCO = ROOT / P["phase_c"]
S = P["scale"]


def log_to(path):
    f = open(path, "a", encoding="utf8")

    def log(entry):
        line = json.dumps(entry, default=str) if not isinstance(entry, str) else entry
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def peak_reset():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def peak_gb():
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


# ------------------------------------------------------------------------------------------------- views and poses
def _look(o, t, up):
    f = np.asarray(t, float) - np.asarray(o, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


def pose_b(fx, family):
    """Camera pose B of a fixture: the original camera moved along its right vector by the protocol's shift, looking
    at the original target. Returns (origin, target, up)."""
    spec = P["camera_pose_b"][family]
    if family in ("near", "sss"):
        o, t = np.asarray(fx.camera["origin"], float), np.asarray(fx.camera["target"], float)
        up = np.array([0., 0., 1.])
    else:
        o, f, r, u = fx.pinhole()
        up = u / np.linalg.norm(u)
        if family == "coat":
            t = np.array(spec["target"], float)
        else:                                          # area: where the original optical axis meets the plane z = 0
            t = o + f / np.linalg.norm(f) * (o[2] / -(f / np.linalg.norm(f))[2])
    _, r, _ = _look(o, t, up)
    return o + spec["shift_right"] * r, t, up


def load_view(view, resolution=None):
    """A fixture (fixtures.load, unchanged scenes) at camera pose A, or with '@B' at camera pose B."""
    name, _, pose = view.partition("@")
    res = resolution or S["resolution"]
    fx = fixtures.load(name, resolution=res)
    if pose == "":
        return fx
    family = name.split(":")[0]
    o, t, up = pose_b(fx, family)
    if family in ("near", "sss"):
        fx.camera = dict(fx.camera, origin=o.tolist(), target=t.tolist())
    elif family == "area":
        _, _, r, _ = fx.pinhole()
        fov = math.degrees(2 * math.atan(np.linalg.norm(r)))
        fx.sensor = mi.load_dict({"type": "perspective", "fov": fov, "fov_axis": "x",
                                  "to_world": mi.ScalarTransform4f.look_at(origin=o.tolist(), target=t.tolist(), up=up.tolist()),
                                  "film": {"type": "hdrfilm", "width": res, "height": res, "rfilter": {"type": "box"}}})
    elif family == "coat":
        _, _, r, _ = fx.pinhole()
        s = float(np.linalg.norm(r))
        fwd, right, upv = _look(o, t, up)
        fx.pinhole = lambda: (o.copy(), fwd.copy(), right * s, upv * s)

        def rays(seed, spp):
            n = res * res
            lane = dr.arange(mi.UInt32, n * spp)
            pix = lane % n
            ii, jj = pix // res, pix % res
            rg = mi.PCG32(size=n * spp, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
            jx, jy = rg.next_float32(), rg.next_float32()
            x = (mi.Float(jj) + jx) * (2.0 / res) - 1.0
            y = 1.0 - (mi.Float(ii) + jy) * (2.0 / res)
            d = dr.normalize(mi.Vector3f(*[fwd[k] + s * x * right[k] + s * y * upv[k] for k in range(3)]))
            return mi.Ray3f(mi.Point3f(*[mi.Float(float(o[k])) for k in range(3)]), d), pix
        fx.rays = rays
    else:
        raise ValueError(view)
    fx.identity = dict(fx.identity, camera_pose="B", camera_origin=o.tolist(), camera_target=t.tolist())
    return fx


def view_tag(view):
    return view.replace(":", "_").replace("@", "_at")


# ----------------------------------------------------------------------------------------------------------- R0
def run_reference(view):
    path = OUT / "reference" / f"{view_tag(view)}_R0.npz"
    if path.exists():
        print(f"skip reference {view}: exists", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fx = load_view(view)
    depth = P["depth"][view.split(":")[0]]
    halves, timing = [], {}
    for h in range(2):
        seed = P["seeds"]["reference"] + 100000 * h
        t = time.perf_counter()
        if callable(fx.reference_bands):
            bands, _ = fx.reference_bands(S["reference_spp_per_half"], seed)
        else:
            b = PHY.tagged_camera(fx, S["reference_spp_per_half"], seed, depth)
            bands = np.stack((b[1], b[2], b[3:].sum(0)))
        timing[f"half{h}_s"] = time.perf_counter() - t
        halves.append(np.asarray(bands, np.float32))
    np.savez_compressed(path, R0=np.stack(halves))
    path.with_suffix(".json").write_text(json.dumps(dict(view=view, identity=fx.identity, depth=depth,
                                                         spp_per_half=S["reference_spp_per_half"], timing=timing),
                                                    indent=1, default=str), encoding="utf8")
    print(json.dumps(dict(reference=view, timing=timing)), flush=True)


# ------------------------------------------------------------------------------------------- learned components
def coat_operators(fx, car, gs, oracle=False):
    """I1 group operators. Coated surfaces (sphere, cube): the WL83 learned compiler's held ER state of the case
    (wl84_learned_states.py output); white surfaces: the Phase C diffuse compiler at their descriptor. oracle=True
    compiles every group from the scene's own physical Mitsuba BSDF instead (the material-conditioning oracle)."""
    from coflo.materials.er import ERResponse
    from coflo.physical.response_sampling import point_response
    from coflo.transport.operator import AngularCompiler
    cfg = P["operators"]["coat"]
    comp = AngularCompiler(car.nz, car.nphi, 7, 11)
    reps = scenes_b.representatives(car, gs, per_group=cfg["per_group"], seed=cfg["representatives_seed"])
    states = json.loads((ROOT / P["wl84_learned_states"]).read_text())["states"]
    case = fx.case.rsplit("_", 1)[0]
    compilers = PC.load_compilers()
    ops, meta = {}, {}
    for g, rr in reps.items():
        spec = fx.specs[g]
        shape = next(sh for sh in fx.scene.shapes() if sh.id() == spec.shape_id)
        diffuse = str(shape.bsdf()).startswith("SmoothDiffuse")
        Ks = []
        for i, (p, q, sc) in enumerate(rr):
            if oracle:
                bind, scale = None, sc
            elif diffuse:
                c, fam = compilers["diffuse"]
                d = np.asarray(mi.traverse(shape.bsdf())["reflectance.value"], np.float64).reshape(3)
                st = c.states(fam, d[None])[0]
                bind, scale = (lambda st_, arm: (lambda si, a: ERResponse(st_, arm=arm)))(st, fam.arm), list(d)
                meta[g] = dict(source="phase_c diffuse compiler", descriptor=d.tolist())
            else:
                st = torch.tensor(states[case]["state"], dtype=torch.float64)
                bind, scale = (lambda st_: (lambda si, a: ERResponse(st_)))(st), [1., 1., 1.]
                meta[g] = dict(source="WL83 learned compiler held state", case=case)
            kw = {} if bind is None else dict(bind=bind)
            Ks.append(comp.compile([point_response(fx, car, p, q, scale, seed=17 + i, **kw)], cfg["per_node"],
                                   seed=cfg["seed"] + 7 * g + i))
        ops[g] = sum(Ks) / len(Ks)
    return ops, meta


def oracle_operators(fx, car, gs):
    """Physical-response operators of a Mitsuba-BSDF fixture (area): each group compiled from the scene's own BSDF at
    its representatives, the representation-capacity oracle for the learned family compilers."""
    from coflo.physical.response_sampling import point_response
    from coflo.transport.operator import AngularCompiler
    cfg = P["operators"]["oracle"]
    comp = AngularCompiler(car.nz, car.nphi, 7, 11)
    reps = scenes_b.representatives(car, gs, per_group=cfg["per_group"], seed=cfg["representatives_seed"])
    ops = {}
    for g, rr in reps.items():
        Ks = [comp.compile([point_response(fx, car, p, q, sc, seed=17 + i)], cfg["per_node"], seed=cfg["seed"] + 7 * g + i)
              for i, (p, q, sc) in enumerate(rr)]
        ops[g] = sum(Ks) / len(Ks)
    return ops


def components(family):
    """Frozen learned components of a fixture family: operators, generator (production and scale-only arm), medium
    kernel, and the generator frame (the Phase C training frame)."""
    out = dict(generator=None, scale=None, medium=None, frame=None)
    if family == "coat":
        return out
    out["operators"] = PC.load_operators(family)
    out["generator"], meta = GT.load(PCO / f"{family}_generator.pt")
    out["scale"], _ = GT.load(PCO / f"{family}_generator_scale_only.pt")
    out["generator_meta"] = meta
    if family == "sss":
        from coflo.training import medium_training as MT
        kernel, _ = MT.load(PCO / "sss_kernel.pt")
        out["kernel"] = kernel
        out["medium"] = PC.load_medium_factory(kernel)
    configure, _ = PC.configure_case(family, "train")
    _, car0, _ = configure(0)
    out["frame"] = PC.frame_of(car0)
    del car0
    return out


def parameter_identity(comp, ops):
    d = dict(operators=tensor_hash(ops))
    for k in ("generator", "scale"):
        if comp.get(k) is not None:
            d[k] = module_hash(comp[k])
    if comp.get("kernel") is not None:
        d["medium_kernel"] = module_hash(comp["kernel"])
    return d


# --------------------------------------------------------------------------------------------- one configuration
class Config:
    """Everything geometry dependent of one configuration: adapter, carrier, material groups, spatial weights, the
    generator's patch geometry and the medium operator. Rebuilt after every edit; no learned parameter changes."""

    def __init__(self, view, comp, ops, seed):
        t0 = time.time()
        self.view = view
        self.fx = load_view(view)
        self.car = SurfaceCarrier(self.fx.specs, device="cuda")
        self.gs = scenes_b.group_scale_fn(self.fx, self.car)
        self.spatial = SpatialWeights(self.car, 7, 5, self.gs, per_node=S["spatial_per_node"], seed=seed + 2)
        self.medium = None
        if comp.get("medium") is not None:
            self.medium, _ = comp["medium"](self.fx, self.car)
        self.geo = None
        if comp.get("generator") is not None:
            F, op = form_factors(self.fx, self.car, S["relation_rays"], seed + 1)
            self.geo = PatchGeometry(self.car, F, op, GT.patch_response_features(self.car, self.gs, ops), comp["frame"])
        torch.cuda.synchronize()
        self.seconds = time.time() - t0


def pixel_rois(fx, domain=None, seed=5, spp=16):
    """surface / medium masks (phase_a.pixel_classes rule); domain marks a further non-surface boundary (dielectric)."""
    res = fx.resolution
    med = PHY.medium_spec_index(fx)
    excluded = {i for i in (med, domain) if i is not None}
    ray, pixel = fx.rays(seed, spp)
    si = fx.scene.ray_intersect(ray)
    index = np.array(fx.shape_index(si)).astype(np.int64)
    valid = np.array(si.is_valid()) & (index < len(fx.specs))
    pix = np.array(pixel)
    surface, medium = np.ones(res * res, bool), np.ones(res * res, bool)
    np.logical_and.at(surface, pix, valid & ~np.isin(index, list(excluded)))
    np.logical_and.at(medium, pix, valid & (index == (med if med is not None else -7)))
    return surface.reshape(res, res), medium.reshape(res, res)


def image(x, res):
    return x.reshape(res, res, 3).cpu().numpy().astype(np.float32)


def camera_bands(cam, base, samples, state, global_names, res):
    """Camera bands [3, H, W, 3] (n = 1, 2, >= 3) of one arm: L1, L2 physical; n >= 3 the states read at x2. On the
    medium boundary: L2 adds q read at x2; first hits read q (n = 1), single (n = 2) and the Global names (n >= 3)."""
    n1, n2 = base["L1"].clone(), base["L2"].clone()
    reads = state.read(cam, samples, ["single"] + list(global_names))
    n3 = sum(reads.values())
    if "q" in state.fields:
        n2 += state.read(cam, samples, ["q"], medium_only=True)["q"]
        x1 = state.read(cam, samples, ["q", "single"] + list(global_names), where="x1")
        n1 += x1["q"]
        n2 += x1["single"]
        n3 = n3 + sum(x1[k] for k in global_names)
    return np.stack([image(v, res) for v in (n1, n2, n3)])


def run_group(group):
    g = P["groups"][group]
    out = OUT / "groups" / group
    done = out / "done.json"
    if done.exists():
        print(f"skip group {group}: done", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "log.jsonl")
    family = g["family"]
    depth = P["depth"][family]
    comp = components(family)
    res = S["resolution"]
    arms = g["arms"]
    records = dict(group=group, family=family, depth=depth, configs={}, edits={}, environment=PC.environment())
    if (out / "records.json").exists():
        records = json.loads((out / "records.json").read_text(encoding="utf8"))
    kept, done_views = {}, {0: set(), 1: set()}
    for h in range(2):
        seed = P["seeds"]["coflo"] + 100000 * h
        files = [out / f"{view_tag(c['view'])}_h{h}.npz" for c in g["configs"]]
        if all(f.exists() for f in files):
            log(dict(event="skip_half", half=h))
            continue
        for f in files:                      # a half is atomic: its edits read states built earlier in the same half
            f.unlink(missing_ok=True)
        log(dict(event="half", half=h, seed=seed))
        for ci, c in enumerate(g["configs"]):
            view = c["view"]
            tag = view_tag(view)
            f_out = out / f"{tag}_h{h}.npz"
            timing = {}
            peak_reset()
            t_edit = time.time()
            ops = comp.get("operators")
            cfg = Config(view, comp, ops if ops is not None else {}, seed + 11 * ci)
            if family == "coat":
                ops, ops_meta = coat_operators(cfg.fx, cfg.car, cfg.gs)
                records.setdefault("operators_meta", ops_meta)
            timing["configuration"] = cfg.seconds
            ident = parameter_identity(comp, ops)
            # production state: built once, read by every camera of this configuration. Cameras are traced after the
            # build, so no camera's records are resident while it runs.
            st = SceneState.build(cfg.fx, cfg.car, ops, cfg.spatial, launches=S["launches"], packets=S["packets"],
                                  seed=seed + 50 + 11 * ci, configuration=cfg.fx.identity, parameters=ident,
                                  generator=comp["generator"], geometry=cfg.geo, medium=cfg.medium,
                                  arms={"scale": comp["scale"]} if comp.get("scale") is not None else None)
            timing.update({f"state_{k}": v for k, v in st.timing.items()})
            timing["peak_gb_build"] = peak_gb()
            imgs = {}
            gnames = [] if comp["generator"] is None else ["explicit", "learned"]
            cams = {}
            for pose in c["cameras"]:
                pv = view if pose == "A" else view.split("@")[0] + "@B"
                cfx = cfg.fx if pose == "A" else load_view(pv)
                ccar = cfg.car                       # pose B: same configuration, so the same carrier addresses
                t0 = time.time()
                cam = TransportCamera(cfx, ccar, S["camera_spp_per_half"], seed + 77 + 1000 * ci + (0 if pose == "A" else 500))
                base, samples = cam.trace()
                torch.cuda.synchronize()
                timing[f"camera_trace_{pose}"] = time.time() - t0
                t0 = time.time()
                imgs[f"prod@{pose}"] = camera_bands(cam, base, samples, st, gnames, res)
                torch.cuda.synchronize()
                timing[f"camera_read_{pose}"] = time.time() - t0
                if pose == "A":
                    timing["edit_to_frame"] = time.time() - t_edit
                    if comp["generator"] is not None:
                        imgs["noG@A"] = camera_bands(cam, base, samples, st, ["explicit"], res)
                        imgs["scale@A"] = camera_bands(cam, base, samples, st, ["explicit", "learned_scale"], res)
                        for k in ("single", "explicit", "learned", "learned_scale"):
                            imgs[f"part_{k}@A"] = image(st.read(cam, samples, [k])[k], res)
                    cams[pose] = (cam, base, samples, cfx)
                else:                                # an added pose's records are dropped after its read
                    cams[pose] = (None, None, None, cfx)
                    del cam, base, samples
                    release_device_memory()
            timing["peak_gb_production"] = peak_gb()
            state_bytes = st.nbytes()
            cam, base, samples, cfx = cams["A"]
            imgs["EMIT@A"] = image(base["EMIT"], res)
            # explicit repeated composition (diagnostic arm): b_3 .. b_(D-1) from the same Single-flight state
            if "explicit_orders" in arms and depth > 3:
                t0 = time.time()
                acc = None
                for k, b in explicit_orders(cfg.fx, cfg.car, ops, cfg.spatial, st.field("single"), 2, depth - 1,
                                            launches=S["launches"], packets=S["packets"], seed=seed + 60 + 11 * ci,
                                            medium=cfg.medium):
                    r = cam.read(samples, b)
                    acc = r if acc is None else acc + r
                    del b
                    release_device_memory()
                imgs["part_explicit_orders@A"] = image(acc, res)
                timing["explicit_orders"] = time.time() - t0
            # stale arm: the pre-edit production state of this half read in this (edited) configuration
            for e in g.get("edits", []):
                if e["to"] == view and (e["from"], h) in kept:
                    old = SceneState.from_dict(kept[(e["from"], h)].to_dict(), cfg.car)
                    imgs["stale@A"] = camera_bands(cam, base, samples, old, gnames, res)
                    records["edits"][f"{e['from']}->{view}"] = dict(stale_matches=old.matches(cfg.fx.identity, ident, cfg.car),
                                                                    updated_matches=st.matches(cfg.fx.identity, ident, cfg.car))
                    del old
            if any(e["from"] == view for e in g.get("edits", [])):
                st.fields.pop("learned_scale", None)
                kept[(view, h)] = st                 # host copy kept for the edits of this half
            done_views[h].add(view)
            for key in [k for k in kept if k[1] == h and not any(e["from"] == k[0] and e["to"] not in done_views[h]
                                                                 for e in g.get("edits", []))]:
                kept.pop(key)
            del st
            release_device_memory()
            # oracle arm: physical-response operators (Single-flight and explicit b_3; no generator)
            if "oracle" in arms:
                t0 = time.time()
                o_ops = (coat_operators(cfg.fx, cfg.car, cfg.gs, oracle=True)[0] if family == "coat"
                         else oracle_operators(cfg.fx, cfg.car, cfg.gs))
                so = SceneState.build(cfg.fx, cfg.car, o_ops, cfg.spatial, launches=S["launches"], packets=S["packets"],
                                      seed=seed + 50 + 11 * ci, configuration=cfg.fx.identity,
                                      parameters=dict(operators=tensor_hash(o_ops)), medium=cfg.medium)
                if comp["generator"] is not None:
                    # explicit b_3 of the oracle operators: S C single
                    inc = _couple(cfg.fx, cfg.car, so.field("single"), S["launches"], S["packets"], seed + 202 + 11 * ci,
                                  cfg.medium)
                    so.add("explicit", _respond(inc, o_ops, cfg.spatial, cfg.medium, cfg.fx, S["launches"], S["packets"],
                                                seed + 57 + 11 * ci))
                    del inc
                imgs["oracle@A"] = camera_bands(cam, base, samples, so, [n for n in ("explicit",) if n in so.fields], res)
                timing["oracle"] = time.time() - t0
                del so, o_ops
                release_device_memory()
            # physical state probes read through the same camera records (state-space control, no reference noise)
            t0 = time.time()
            phys = {"Y2": FunctionalField(cfg.car, 5, 11)}
            if depth > 3:
                phys["Yh"] = FunctionalField(cfg.car, 5, 11)
            probe_states(cfg.fx, cfg.car, phys, depth, S["packets"], S["launches"], seed + 900 + 11 * ci)
            for k in list(phys):
                imgs[f"phys_{k}@A"] = image(cam.read(samples, phys[k]), res)
            del phys                                 # (no loop name may keep a state: it would outlive this configuration)
            release_device_memory()
            timing["physical_probes"] = time.time() - t0
            surface, medium = pixel_rois(cfg.fx)
            rois = {"surface@A": surface, "medium@A": medium}
            if "B" in cams:
                rois["surface@B"], rois["medium@B"] = pixel_rois(cams["B"][3])
            np.savez_compressed(f_out, **imgs, **{f"roi_{k}": v for k, v in rois.items()})
            records["configs"].setdefault(view, {})[f"h{h}"] = dict(timing=timing, state_bytes=state_bytes,
                                                                    patches=cfg.car.NP, identity=cfg.fx.identity)
            log(dict(event="config", config=view, half=h, timing=timing, state_gb=round(state_bytes / 1e9, 3)))
            (out / "records.json").write_text(json.dumps(records, indent=1, default=str), encoding="utf8")
            del cfg, cams, cam, base, samples, cfx   # the loop names too: they would hold this camera's records
            release_device_memory()
    (out / "records.json").write_text(json.dumps(records, indent=1, default=str), encoding="utf8")
    done.write_text(json.dumps(dict(done=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1), encoding="utf8")


# --------------------------------------------------------------------------------------------- I6 sequences
def sequence_allow(fx, order_sets):
    """trace_light allow callable: order k (1-based) allows hits whose spec index is in order_sets[k - 1]."""
    def allow(order, si, index):
        if order > len(order_sets):
            return mi.Bool(False)
        ok = mi.Bool(False)
        for s in order_sets[order - 1]:
            ok |= dr.eq(index, mi.UInt32(s))
        return ok
    return allow


def run_sequence(name):
    sq = P["sequences"][name]
    out = OUT / "sequences"
    f_out = out / f"{name}.npz"
    if f_out.exists():
        print(f"skip sequence {name}: exists", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / f"{name}.log")
    res = S["resolution"]
    imgs, info = {}, dict(sequence=name, spec=sq)
    for h in range(2):
        seed = P["seeds"]["sequence"] + 100000 * h
        if sq["fixture"] == "dielectric_room":
            fx = scenes_b.DielectricRoom(res)
        else:
            fx = load_view(sq["fixture"])
        car = SurfaceCarrier(fx.specs, device="cuda")
        gs = scenes_b.group_scale_fn(fx, car)
        spatial = SpatialWeights(car, 7, 5, gs, per_node=S["spatial_per_node"], seed=seed + 2)
        idx = {s.shape_id: i for i, s in enumerate(fx.specs)}
        # learned operators of the fixture
        if sq["operators"] == "coat":
            ops, _ = coat_operators(fx, car, gs)
        elif sq["operators"] == "dielectric_room":
            ops, _ = scenes_b.learned_operators(fx, car, gs, PC.load_compilers(), P["operators"]["dielectric_room"]["per_node"],
                                                seed=P["operators"]["dielectric_room"]["seed"])
        else:
            ops = PC.load_operators(sq["operators"])
        oracle = (coat_operators(fx, car, gs, oracle=True)[0] if sq["operators"] == "coat"
                  else oracle_operators(fx, car, gs)) if sq.get("oracle") else None
        domains = {}
        if sq.get("medium"):
            from coflo.training import medium_training as MT
            kernel, _ = MT.load(PCO / "sss_kernel.pt")
            domains["medium"], _ = PC.load_medium_factory(kernel)(fx, car)
        if sq.get("dielectric"):
            from coflo.materials.dielectric import LearnK, load_boundary_net
            from coflo.transport.domain import DielectricOperator
            dom, rig = fx.dielectric_domain()
            net = load_boundary_net(scenes_b.WL130B_CHECKPOINTS[P["dielectric"]["checkpoint_seed"]], device="cuda")
            domains["dielectric"] = DielectricOperator(car, idx["object"], dom, rig, LearnK(dom, net),
                                                       max_internal_hits=P["dielectric"]["max_internal_hits"])
        order_specs = [[idx[s] for s in step["surfaces"]] for step in sq["orders"]]
        cam = TransportCamera(fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        for arm, arm_ops in (("learned", ops), ("oracle", oracle)):
            if arm_ops is None:
                continue
            state = None
            for k, step in enumerate(sq["orders"]):
                allowed = torch.tensor(sorted(order_specs[k]), device="cuda")
                on = torch.isin(car.patch_surface, allowed)                 # patches of the allowed surfaces
                gset = {int(g) for g, (pp, _) in spatial.groups.items() if g >= 0 and bool(on[pp].any())}
                dom = [domains[d] for d in step.get("domains", [])]
                if k == 0:
                    inc = _source(fx, car, S["packets"], S["launches"], seed + 31, dom or None)
                else:
                    inc = _couple(fx, car, state, S["launches"], S["packets"], seed + 101 * k, dom or None)
                    del state
                state = apply_response(inc, arm_ops, spatial, groups=gset)
                state.values.view(car.NP, -1, 3)[~on] = 0          # a group may extend onto other surfaces
                for j, d in enumerate(dom):
                    d(inc, state, adapter=fx, launches=S["launches"], packets=S["packets"], seed=seed + 7 * k + 31 * j)
                del inc
                release_device_memory()
            imgs[f"{arm}_h{h}"] = image(cam.read(samples, state), res)
            del state
            release_device_memory()
        phys = {f"b{len(sq['orders'])}": FunctionalField(car, 5, 11)}
        probe_states(fx, car, phys, len(sq["orders"]) + 1, S["packets"], S["launches"], seed + 900,
                     allow=sequence_allow(fx, order_specs))
        imgs[f"phys_h{h}"] = image(cam.read(samples, next(iter(phys.values()))), res)
        del phys
        release_device_memory()
        domain_index = idx.get("object") if sq.get("dielectric") else None
        surface, medium = pixel_rois(fx, domain_index)
        imgs["roi_surface"], imgs["roi_medium"] = surface, medium
        log(dict(event="half", half=h, seed=seed))
        # everything of this half, before the next half builds its own (the medium operator and camera records hold GBs)
        del fx, car, cam, base, samples, gs, spatial, ops, oracle, domains, dom
        release_device_memory()
    np.savez_compressed(f_out, **imgs)
    (out / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf8")


# --------------------------------------------------------------------------------------------- I5 dielectric
class UninformedSplit:
    """I5 ablation: the WL130B structural prior (mirror and Snell directions, TIR classification) with an uninformed
    energy split, the cosine-weighted hemispherical mean of the smooth Fresnel reflectance on each side (TIR counted
    as total reflection) in place of the per-incidence split."""
    name = "uninformed"

    def __init__(self, dom):
        from coflo.materials.dielectric import prior
        self.dom, self.prior = dom, prior
        mu = (torch.arange(200000, dtype=torch.float64) + .5) / 200000          # cos theta, cosine-weighted: 2 mu d mu
        self.mean = {side: float((2 * mu * self._fresnel(mu, side)).mean()) for side in ("out", "in")}

    def _fresnel(self, c, side):
        eta = self.dom.ior if side == "out" else 1.0 / self.dom.ior
        s2 = (1 - c ** 2) / eta ** 2
        ct = torch.sqrt((1 - s2).clamp_min(0))
        rs = ((c - eta * ct) / (c + eta * ct)) ** 2
        rp = ((eta * c - ct) / (eta * c + ct)) ** 2
        return torch.where(s2 >= 1, torch.ones_like(c), .5 * (rs + rp))

    def interact(self, d, n_out, inside, gen):
        nn, cos_i, w_m, w_s, cos_t, tir = self.prior(d, n_out, inside, self.dom.ior)
        f = self.mean["in" if inside else "out"]
        tr = torch.where(tir, torch.ones_like(cos_i), torch.full_like(cos_i, f))
        return w_m, tr, w_s, 1.0 - tr, tir


def run_dielectric():
    out = OUT / "dielectric"
    f_out = out / "S128.npz"
    if f_out.exists():
        print("skip dielectric: exists", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "S128.log")
    from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net
    from coflo.transport.domain import DielectricOperator
    res, cfg = S["resolution"], P["dielectric"]
    imgs, timing = {}, {}
    for h in range(2):
        seed = P["seeds"]["dielectric"] + 100000 * h
        fx = scenes_b.DielectricRoom(res)
        car = SurfaceCarrier(fx.specs, device="cuda")
        gs = scenes_b.group_scale_fn(fx, car)
        spatial = SpatialWeights(car, 7, 5, gs, per_node=S["spatial_per_node"], seed=seed + 2)
        ops, _ = scenes_b.learned_operators(fx, car, gs, PC.load_compilers(), P["operators"]["dielectric_room"]["per_node"],
                                            seed=P["operators"]["dielectric_room"]["seed"])
        dom, rig = fx.dielectric_domain()
        spec = next(i for i, s in enumerate(fx.specs) if s.shape_id == "object")
        net = load_boundary_net(scenes_b.WL130B_CHECKPOINTS[cfg["checkpoint_seed"]], device="cuda")
        cam = TransportCamera(fx, car, S["camera_spp_per_half"], seed + 77)
        base, samples = cam.trace()
        for k in ("L1", "L2"):
            imgs[f"{k}_h{h}"] = image(base[k], res)
        for arm, resp in (("learn", LearnK(dom, net)), ("phys", PhysK(dom)), ("uninformed", UninformedSplit(dom))):
            D = DielectricOperator(car, spec, dom, rig, resp, max_internal_hits=cfg["max_internal_hits"])
            t0 = time.time()
            st = SceneState.build(fx, car, ops, spatial, launches=S["launches"], packets=S["packets"], seed=seed + 50,
                                  configuration=fx.identity, parameters=dict(operators=tensor_hash(ops), boundary=arm),
                                  medium=D)
            for name in ("q", "single"):
                imgs[f"{arm}_{name}_h{h}"] = image(st.read(cam, samples, [name])[name], res)
            # explicit b_3
            inc = _couple(fx, car, st.field("single"), S["launches"], S["packets"], seed + 202, D)
            b3 = _respond(inc, ops, spatial, D, fx, S["launches"], S["packets"], seed + 57)
            del inc
            imgs[f"{arm}_explicit_h{h}"] = image(cam.read(samples, b3), res)
            del b3, st
            release_device_memory()
            timing[f"{arm}_h{h}"] = time.time() - t0
            log(dict(event="arm", arm=arm, half=h, seconds=timing[f"{arm}_h{h}"]))
        phys = {k: FunctionalField(car, 5, 11) for k in ("q", "Y2", "b3")}
        probe_states(fx, car, phys, 4, S["packets"], S["launches"], seed + 900)
        for k in list(phys):
            imgs[f"phys_{k}_h{h}"] = image(cam.read(samples, phys[k]), res)
        del phys
        release_device_memory()
        surface, _ = pixel_rois(fx, spec)
        imgs["roi_surface"] = surface
        del fx, car, cam, base, samples, gs, spatial, ops, D, resp, net, dom, rig
        release_device_memory()
    np.savez_compressed(f_out, **imgs)
    (out / "S128.json").write_text(json.dumps(dict(timing=timing, config=cfg), indent=1), encoding="utf8")


# --------------------------------------------------------------------------------------------- accounting
def run_accounting():
    path = OUT / "accounting.json"
    if path.exists():
        print("skip accounting: exists", flush=True)
        return
    from coflo.materials import compiler as CM
    from coflo.training import medium_training as MT
    from coflo.materials.dielectric import load_boundary_net
    acc = dict(parameters={}, training_seconds={}, operator_entries={})
    for fam in ("diffuse", "rough_conductor"):
        c, _, meta = CM.load(PCO / f"{fam}_compiler.pt")
        acc["parameters"][f"compiler_{fam}"] = sum(p.numel() for p in c.parameters())
        log = PCO / f"{fam}_compiler.json"
        if log.exists():
            acc["training_seconds"][f"compiler_{fam}"] = json.loads(log.read_text()).get("seconds")
    kernel, _ = MT.load(PCO / "sss_kernel.pt")
    acc["parameters"]["medium_kernel"] = sum(p.numel() for p in kernel.parameters())
    acc["training_seconds"]["medium_kernel"] = json.loads((PCO / "sss_kernel.json").read_text()).get("seconds")
    for case in ("near", "area", "sss"):
        model, _ = GT.load(PCO / f"{case}_generator.pt")
        acc["parameters"][f"generator_{case}"] = sum(p.numel() for p in model.parameters())
        hist = [json.loads(l) for l in open(PCO / f"{case}_generator.log", encoding="utf8") if l.startswith("{")]
        steps = [e for e in hist if "step" in e and "event" not in e]
        acc["training_seconds"][f"generator_{case}_steps_total"] = None if not steps else steps[-1].get("seconds")
        ops = torch.load(PCO / f"{case}_operators.pt", map_location="cpu", weights_only=False)
        acc["operator_entries"][case] = {str(g): int(K.numel()) for g, K in ops["operators"].items()}
        acc["training_seconds"][f"operators_{case}"] = ops["meta"].get("seconds")
    net = load_boundary_net(scenes_b.WL130B_CHECKPOINTS[P["dielectric"]["checkpoint_seed"]])
    acc["parameters"]["wl130b_boundary_net"] = sum(p.numel() for p in net.parameters())
    acc["note"] = ("Generator step seconds are the logged wall time of the last training process segment; the chain log "
                   "(phase_c/run.status) gives the start and end of every step.")
    path.write_text(json.dumps(acc, indent=1), encoding="utf8")
    print(json.dumps(acc, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["reference", "group", "sequence", "dielectric", "requalify", "accounting"])
    ap.add_argument("name", nargs="?")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "reference":
        run_reference(a.name)
    elif a.step == "group":
        run_group(a.name)
    elif a.step == "sequence":
        run_sequence(a.name)
    elif a.step == "dielectric":
        run_dielectric()
    elif a.step == "accounting":
        run_accounting()
    elif a.step == "requalify":
        import requalify_i5
        requalify_i5.main()


if __name__ == "__main__":
    main()
