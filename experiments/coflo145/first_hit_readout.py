"""WL145 measurement: the canonical camera's first-hit readout (coflo.rendering.transport_camera.trace_first) on the
room fixture with diffuse, glossy, mirror and glass surfaces, against a path tracer.

Scene configuration and measurement only; every mechanism is canonical code (coflo/). For each case and pose:

  state      s traced, q = S s, then b_2 .. b_K by the composition's explicit orders (the physical control of the
             higher orders: compiled operators, no learned generator), with the coupling C
               traced  coflo.transport.coupling (rays), the dielectric domain on its ray interface
               links   coflo.transport.link_coupling on the link relation (no rays), the domain on its state interface;
                       arms named <setting>_source take s from the relation as well (the light as a sender surface);
                       arms named <setting>_fast do that and apply the responses in their rotation form
                       (coflo.transport.operator.RotationOperator)
               learned_<setting>  the production composition on the relation: s and C from the relation, the Global part
                       from the trained generator (L_1 of WL145 dev3, diffuse fixture only, not retrained); orders
                       <= 7 at the first hit, <= 8 at the second
  camera     first   EMIT + L1 + H, H = T (b_2 + .. + b_K) read at the first non-delta hit              (orders <= K)
             firstx  the same, with lobes narrower than one direction bin continued like delta events (only where
                     the scene has such a lobe)
             second  EMIT + L1 + L2 + H, H = W1 (b_2 + .. + b_(K-1)) read at the second hit            (orders <= K)
  reference  Mitsuba path integrator, two independent halves; orders <= K where no surface is a delta scatterer
             (there every scattering counts alike), else to depth 64 (a camera-side delta event is not an order of
             the readout, so the two truncations cannot be matched; K is chosen so that the tail is small)

    python first_hit_readout.py <out folder> [--case diffuse mirror_floor ...] [--pose rest]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, S, torch                                                  # noqa: E402
import mitsuba as mi                                                            # noqa: E402
from links_fused import FusedLinks                                              # noqa: E402
from coflo.geometry.convex import Domain, Rigid                                 # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec                 # noqa: E402
from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net         # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter          # noqa: E402
from coflo.physical.response_sampling import lobe_half_angles, point_response   # noqa: E402
from coflo.physical.tracing import dielectric_spec_index                        # noqa: E402
from coflo.rendering.transport_camera import TransportCamera                    # noqa: E402
from coflo.transport.compose import coflo_response, explicit_orders             # noqa: E402
from coflo.transport.domain import DielectricOperator                           # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.link_coupling import LinkCoupling, scene_coupling          # noqa: E402
from coflo.transport.operator import AngularCompiler, DiffuseResponse, SpatialWeights, rotation_operators    # noqa: E402
from coflo.transport.readout import assemble_values                             # noqa: E402

GREY = dict(type="rgb", value=[.9, .9, .9])
gloss = lambda alpha: dict(type="roughconductor", alpha=alpha, distribution="ggx", specular_reflectance=GREY)
MIRROR = dict(type="conductor", specular_reflectance=GREY)
GLASS = dict(type="dielectric", int_ior=1.5, ext_ior=1.0)
CASES = {                                       # case -> {shape: BSDF replacing the fixture's diffuse one}
    "diffuse": {},
    "glossy_floor_0.20": dict(floor=gloss(.20)),
    "glossy_floor_0.05": dict(floor=gloss(.05)),
    "glossy_cube_0.10": dict(cube=gloss(.10)),
    "mirror_floor": dict(floor=MIRROR),
    "mirror_cube": dict(cube=MIRROR),
    "glass_sphere": dict(sphere=GLASS),
}
BOUNDARY = HERE.parents[1].parent / "ReST-GI/results/mch130/stageT/C2_SMOOTH_seed13001.pt"    # WL130B boundary response
GENERATOR = HERE.parents[1] / "results/coflo145/dev3/models/L_1.pt"
LINKS = {"level1": dict(eps=1., max_level=6, vis_level=1, r0=1, eps_r=4., max_r=1),
         "level2": dict(eps=1., max_level=6, vis_level=2, r0=2, eps_r=4., max_r=2)}
# link arms: <level>_fast[_<variant>]; the variants change the relation's sender elements
VARIANTS = {"": {}, "nolobe": dict(lobes=None), "floor16": dict(lobe_floor=1 / 16),
            "min": dict(min_level=2)}             # sender elements no coarser than a node interval of the 5-node lattice
MIN_LOBE = 2 * np.pi / 16                       # one direction bin of the carrier (nphi = 16): narrower lobes are continued
PASS = 16                                       # Mitsuba 3.5.1: more samples in one call do not lower the noise in proportion


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Scene:
    """The fixture room (analytic carrier) with the case's materials: adapter, carrier, one compiled operator per
    material group (the scene's own BSDF at a representative point), spatial weights (stratified: the fixture's own 16
    independent draws a node show as blotches in a read at the first hit), and the dielectric domain."""

    def __init__(self, case, pose, resolution, per_node=512, seed=L.OPERATOR_SEED, spatial=256):
        self.case, self.pose, mats = case, pose, CASES[case]
        poses = L.POSES[pose]
        self.diel, self.domain_parts, self.delta = None, None, False
        self.domain_atoms, self.roulette = None, None           # the dielectric domain's settings (main sets them)
        if not mats:                            # the fixture of the earlier WL145 runs (one diffuse operator, albedo as scale)
            fx = L.fixture("P", pose, resolution)
            # The fixture compiles its operator from a plain callable (drawn directions alone, whose sampling error a
            # read at the first hit shows as radial streaks); here the same response is compiled with its value.
            fx.ops = {0: AngularCompiler(4, 16, 7, 11).compile([DiffuseResponse(seed=1)], per_node, seed=1)}
            self.scene, self.adapter, self.carrier, self.meshes = fx.scene, fx.adapter, fx.carrier, fx.meshes
            self.ops, self.group_scale = fx.ops, fx.group_scale
            self.spatial = SpatialWeights(fx.carrier, 7, 5, fx.group_scale, per_node=spatial, seed=seed + 1, stratified=True)
            self.info = [dict(group=0, bsdf="SmoothDiffuse", surfaces=[s.shape_id for s in fx.adapter.specs])]
            return
        d = S.scene_dict("primitive", poses, S.objects(L.LEVEL), resolution)
        for name, bsdf in mats.items():
            d[name]["bsdf"] = bsdf
        self.delta = any(b["type"] in ("conductor", "dielectric") for b in mats.values())
        self.scene = mi.load_dict(d)
        self.meshes = {"sphere": None, "cube": None}
        glass = [k for k, b in mats.items() if b["type"] == "dielectric"]
        ad = self.adapter = MeshSceneAdapter(self.scene, S.WALL_PATCH, sizes=dict(L.ARMS["P"][1]),
                                             dielectric=dict(shape_id=glass[0], max_internal=32) if glass else None)
        box = tuple((poses["cube"] @ np.diag([S.CUBE] * 3 + [1.0])).reshape(-1).tolist())
        ad.specs = [SurfaceSpec(s.shape_id, "box", box, s.patch_size) if s.shape_id == "cube" else s for s in ad.specs]
        car = self.carrier = SurfaceCarrier(ad.specs, device="cuda")
        self.groups = MaterialGroups(ad, car)
        self.info = [dict(group=g["group"], bsdf=g["bsdf"], surfaces=g["surfaces"]) for g in self.groups.info]
        self.diel = dielectric_spec_index(ad)
        domain_groups = set()
        if self.diel is not None:
            domain_groups.add(int(self.groups.of_spec[self.diel]))

        def group_scale(patch, q):
            g, s = self.groups.group_scale(patch, q)
            if self.diel is not None:
                g = torch.where(car.patch_surface[patch] == self.diel, torch.full_like(g, -1), g)
            return g, s
        self.group_scale = group_scale
        comp = AngularCompiler(car.nz, car.nphi, 7, 11)
        self.ops = {}
        for g, rr in self.groups.representatives(per_group=1, seed=seed).items():
            if g in domain_groups:
                continue
            p, q, sc = rr[0]
            self.ops[g] = comp.compile([point_response(ad, car, p, q, sc, seed=17)], per_node, seed=seed + 7 * g)
        self.spatial = SpatialWeights(car, 7, 5, group_scale, per_node=spatial, seed=seed + 1, stratified=True)
        if self.diel is not None:
            dom = Domain("SPH", [("ball", (0, 0, 0), S.RADIUS)], faces=["sphere"], device="cuda")
            rig = Rigid(None, poses[glass[0]][:3, 3], device="cuda")
            response = LearnK(dom, load_boundary_net(BOUNDARY, device="cuda")) if BOUNDARY.exists() else PhysK(dom)
            self.domain_parts = (dom, rig, response)
            self.boundary_response = type(response).__name__

    def domain(self, interface):
        if self.domain_parts is None:
            return None
        dom, rig, response = self.domain_parts
        return DielectricOperator(self.carrier, self.diel, dom, rig, response, max_internal_hits=16, interface=interface,
                                  state_atoms=self.domain_atoms, roulette=self.roulette)


def build_state(sc, K, coupling, medium, launches, packets, seed, ops=None):
    """R_K = b_2 + .. + b_K and R_(K-1) on the host, the total flux of every order and the seconds spent."""
    ad, car = sc.adapter, sc.carrier
    ops = sc.ops if ops is None else ops
    kept = {}
    t0 = sync()
    times = coflo_response(ad, car, ops, sc.spatial, lambda n, f: kept.__setitem__(n, f), launches=launches, packets=packets,
                           seed=seed, medium=medium, coupling=coupling)
    single = kept.pop("single")
    kept.clear()
    total = single.values.cpu().clone()
    orders = {2: float(total.sum())}
    before = None
    for k, field in explicit_orders(ad, car, ops, sc.spatial, single, 2, K, launches=launches, packets=packets, seed=seed + 50,
                                    medium=medium, coupling=coupling):
        if k == K:
            before = total.clone()
        host = field.values.cpu()
        total += host
        orders[k] = float(host.sum())
    del single, field
    return total, before, orders, dict(times, total=sync() - t0)


def generator(sc):
    """The trained generator of WL145 (L_1 of dev3) and the pose-free inputs of its factors."""
    from coflo.training import global_training as GT
    from coflo.transport.persistent_generator import LocalGeometry
    c = torch.load(GENERATOR, map_location="cpu", weights_only=False)
    net = B.model(c["arm"]).to("cuda").eval()
    net.load_state_dict(c["state"])
    return net, LocalGeometry(sc.carrier, GT.patch_response_features(sc.carrier, sc.group_scale, sc.ops))


def reference(scene, depth, spp, seed):
    """Two independent halves of (orders <= depth, emitters and direct light only): [2, 2, pixels, 3]."""
    out = []
    for half in range(2):
        pair = []
        for md in (depth + 1, 2):
            integrator = mi.load_dict(dict(type="path", max_depth=md, rr_depth=1000))
            acc = None
            for k in range(spp // PASS):
                img = np.asarray(mi.render(scene, integrator=integrator, spp=PASS, seed=seed + 100000 * half + 1000 * md + k), np.float64)
                img = np.where(np.isfinite(img), img, 0.)
                acc = img if acc is None else acc + img
            pair.append((acc / (spp // PASS)).reshape(-1, 3))
        out.append(pair)
    return np.array(out)


def lum(x):
    return x @ np.array([.2126, .7152, .0722])


def compare(image, ra, rb, mask=None):
    """Relative to the reference's mean luminance (in the mask): root mean square difference to the mean of the two
    halves, the same with the reference's noise taken out (product of the differences to each half), and the mean."""
    a, b, x = lum(ra), lum(rb), lum(image)
    w = np.ones_like(x) if mask is None else mask
    n = w.sum()
    scale = (w * (a + b)).sum() / 2 / n
    return dict(rmse=float(np.sqrt((w * (x - (a + b) / 2) ** 2).sum() / n) / scale),
                rmse_without_reference_noise=float(np.sqrt(max((w * (x - a) * (x - b)).sum() / n, 0.)) / scale),
                mean=float((w * (x - (a + b) / 2)).sum() / n / scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--case", nargs="+", default=list(CASES))
    ap.add_argument("--pose", nargs="+", default=["rest"])
    ap.add_argument("--arms", nargs="+", default=["traced", "level1", "level2"])
    ap.add_argument("--orders", type=int, default=12)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--spp", type=int, default=256, help="camera samples a pixel")
    ap.add_argument("--reference-spp", type=int, default=2048, help="per half")
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--packets", type=int, default=1 << 22)
    ap.add_argument("--seed", type=int, default=145900)
    ap.add_argument("--per-node", type=int, default=512, help="samples per incident node when the operators are compiled")
    ap.add_argument("--spatial", type=int, default=256, help="stratified samples per incident node of the spatial weights")
    ap.add_argument("--domain-atoms", type=int, default=None,
                    help="atoms the dielectric domain draws from its boundary state per application (default: launches x packets)")
    ap.add_argument("--roulette", type=float, default=None, help="unbiased early end of atoms inside the dielectric domain")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B.add_placements("test", 8, 145300)
    K = a.orders
    rows = []
    for case in a.case:
        for pose in a.pose:
            tag = f"{case}_{pose}"
            sc = Scene(case, pose, a.resolution, per_node=a.per_node, spatial=a.spatial)
            sc.domain_atoms, sc.roulette = a.domain_atoms, a.roulette
            bands = {}
            car = sc.carrier
            row = dict(case=case, pose=pose, patches=int(car.NP), orders=K, delta_surfaces=sc.delta,
                       groups=sc.info,
                       boundary_response=getattr(sc, "boundary_response", None), arms={})
            def load_reference(depth):
                ref_file = out / f"reference_{tag}_depth{depth}.npz"
                if not ref_file.exists():
                    t0 = time.perf_counter()
                    r_ = reference(sc.scene, depth, a.reference_spp, a.seed + 7)
                    np.savez_compressed(ref_file, reference=r_.astype(np.float32), seconds=time.perf_counter() - t0)
                return np.load(ref_file)["reference"].astype(np.float64)

            ref = load_reference(64 if sc.delta else K)
            full_a, full_b, direct = ref[0, 0], ref[1, 0], (ref[0, 1] + ref[1, 1]) / 2
            masks = {k: v.astype(np.float64) for k, v in S.object_masks(sc).items()}
            rest = 1 - sum(masks.values())
            regions = dict(masks, room=rest)
            # camera-side passes, once per scene
            cam = TransportCamera(sc.adapter, car, a.spp, L.CAMERA_SEED)
            host = lambda d: {k: v.cpu().numpy() for k, v in d.items()}
            lobes = lobe_half_angles(sc.adapter, car)
            row["lobe_half_angle_degrees"] = {s.shape_id: (round(float(np.degrees(v)), 2) if np.isfinite(v) else None)
                                              for s, v in zip(sc.adapter.specs, lobes.tolist())}
            narrow = bool(((lobes > 1e-3) & (lobes < MIN_LOBE)).any())          # a non-delta lobe below one direction bin
            link_lobes = lobes                                                  # for the relation's sender elements
            readouts, row["camera"] = [], {}
            for name in ("first", "firstx", "second"):
                if name == "firstx" and not narrow:
                    continue
                t0 = sync()
                base, rec = cam.trace() if name == "second" else cam.trace_first(min_lobe=MIN_LOBE if name == "firstx" else None)
                seconds = sync() - t0
                base = host(base)
                low = base["EMIT"] + base["L1"] + (base["L2"] if name == "second" else 0.)
                # the camera's part that is the direct light at the first visible surface, for the indirect split
                split = base["EMIT"] + base["L1"] if (name != "firstx" and not sc.delta) else None
                readouts.append(dict(name=name, records=rec, low=low, split=split, second=name == "second"))
                row["camera"][name] = dict(trace_seconds=seconds, records=int(len(rec["pixel"])),
                                           open_fraction=float(base["open"][:, 0].mean()) if "open" in base else None)
                bands[f"low_{name}"] = low.astype(np.float32)
            row["low_first"] = compare(readouts[0]["low"], ref[0, 1], ref[1, 1]) if not sc.delta else None

            def read(records, values):
                v = values.to("cuda").clone()
                assemble_values(v, car, (5, 5, 11, 11), reconstruct=False)
                t = sync()
                h = cam.read(records, FunctionalField(car, 5, 11, values=v))
                return h.cpu().numpy(), sync() - t

            def evaluate(arm, r, states, references):
                """states / references: per readout kind (first, second) the state read and the reference halves."""
                for ro in readouts:
                    kind = "second" if ro["second"] else "first"
                    h, seconds = read(ro["records"], states[kind])
                    img, (ra, rb) = ro["low"] + h, references[kind]
                    bands[f"{ro['name']}_{arm}"] = img.astype(np.float32)
                    r[ro["name"]] = dict(read_seconds=seconds, image=compare(img, ra, rb),
                                         indirect=compare(img - ro["split"], ra - direct, rb - direct) if ro["split"] is not None else None,
                                         regions={k: compare(img, ra, rb, m) for k, m in regions.items() if m.sum() > 50})
                row["arms"][arm] = r
                print(tag, arm, json.dumps({ro["name"]: (round(r[ro["name"]]["image"]["rmse_without_reference_noise"], 4),
                                                         round(r[ro["name"]]["image"]["mean"], 4)) for ro in readouts}), flush=True)

            for arm in a.arms:
                if arm.startswith("learned_"):
                    if case != "diffuse":
                        continue
                    t0 = sync()
                    coupling = scene_coupling(sc.adapter, car, ordered=True, lobes=link_lobes,
                                              **LINKS[arm[len("learned_"):].replace("_fast", "")])
                    info = dict(entries=len(coupling.rel.row), source_entries=len(coupling.src.row), relation_seconds=sync() - t0)
                    net, local = generator(sc)
                    ops = rotation_operators(sc.ops, car) if arm.endswith("_fast") else sc.ops
                    kept = {}
                    t0 = sync()
                    times = coflo_response(sc.adapter, car, ops, sc.spatial, lambda n, f: kept.__setitem__(n, f.values.cpu()),
                                           launches=a.launches, packets=a.packets, seed=a.seed + 1, generator=net,
                                           geometry=(local, coupling.rel), coupling=coupling)
                    times["total"] = sync() - t0
                    R = kept["single"] + kept["explicit"] + kept["learned"]
                    refs = {}
                    for kind, depth in (("first", B.DEPTH - 1), ("second", B.DEPTH)):
                        rf = load_reference(depth)
                        refs[kind] = (rf[0, 0], rf[1, 0])
                        bands[f"reference_{kind}_{arm}"] = ((rf[0, 0] + rf[1, 0]) / 2).astype(np.float32)
                    evaluate(arm, dict(info, state_seconds=times, reference_depth=dict(first=B.DEPTH - 1, second=B.DEPTH)),
                             dict(first=R, second=R), refs)
                    del coupling, net, local, kept, R
                    L.release()
                    continue
                ops = None
                if arm == "traced":
                    coupling, medium, info = None, sc.domain("rays"), {}
                else:
                    t0 = sync()
                    if arm.endswith("_source") or "_fast" in arm:
                        level, fast, variant = arm.partition("_fast") if "_fast" in arm else (arm.rsplit("_", 1)[0], "", "")
                        settings = dict(LINKS[level], lobes=link_lobes)
                        settings.update(VARIANTS[variant.lstrip("_")])
                        coupling = scene_coupling(sc.adapter, car, **settings)
                        rel = coupling.rel
                        if fast:
                            ops = rotation_operators(sc.ops, car)
                    else:
                        rel = FusedLinks(car, angles=True, ordered=False, **LINKS[arm])
                        coupling = LinkCoupling(rel)
                    medium = sc.domain("state")
                    info = dict(entries=len(rel.row), relation_seconds=sync() - t0)
                    if getattr(coupling, "src", None) is not None:
                        info["source_entries"] = len(coupling.src.row)
                RK, RK1, orders, times = build_state(sc, K, coupling, medium, a.launches, a.packets, a.seed + 1, ops)
                evaluate(arm, dict(info, state_seconds=times, order_flux=orders), dict(first=RK, second=RK1),
                         dict(first=(full_a, full_b), second=(full_a, full_b)))
                del coupling, medium, RK, RK1
                L.release()
            np.savez_compressed(out / f"bands_{tag}.npz", **bands, **{f"mask_{k}": v.astype(np.float32) for k, v in regions.items()})
            rows.append(row)
            (out / "first_hit_readout.json").write_text(json.dumps(dict(args=vars(a), rows=rows), indent=1), encoding="utf8")
            del cam, readouts, sc
            L.release()


if __name__ == "__main__":
    main()
