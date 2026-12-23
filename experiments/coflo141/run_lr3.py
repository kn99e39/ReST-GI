"""WL141 E4: real mesh qualification on LR3 (protocol 5.5). Reads the arrays cached by lr3_cache.py.

    python run_lr3.py scene --cache lr3_meshes.npz --out DIR      (a) economics, (b) camera-hit round trip, (f) budget
    python run_lr3.py objects --cache lr3_meshes.npz --out DIR    (c) rigid edits, (d) field representation
                                                                  (arms already in lr3_objects.json are kept)
    python run_lr3.py transport --cache lr3_meshes.npz --out DIR [--worker K --workers N]   (e) cushion in the room

The LR3 scene file is not edited: shapes are rebuilt from the cached vertex arrays (world coordinates as loaded) with
diffuse stand-in materials, which the carrier never reads.
"""
import argparse, json, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch

DEV = "cuda"
DT = torch.float64
OBJECTS = {"Cushions_0001": 0.125, "Sofa_0001": 0.25}      # object -> patch size of (c), (d)
SCENE_PATCH = 0.25
IMPORTED = dict(chart="area", frame="reference", sweep="class")
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")
CHART_TENSORS = ("keys", "p_cls", "p_axes", "patch_area", "p_amin", "p_amax", "t_ab", "t_rho", "t_plane", "t_normal", "t_axes")


def load(cache):
    d = np.load(cache, allow_pickle=False)
    meshes = {}
    for sid in d["ids"].tolist():
        meshes[sid] = (d[f"V|{sid}"], d[f"F|{sid}"], d[f"N|{sid}"] if f"N|{sid}" in d.files else None, bool(d[f"two|{sid}"]))
    return d, meshes


def centred(mesh):
    V, F, N, two = mesh
    centre = 0.5 * (V.min(0) + V.max(0))
    return V - centre, F, N


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def scene_part(args):
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scene141 as S
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.transport.readout import node_correspondence
    d, meshes = load(args.cache)
    tmp = tempfile.TemporaryDirectory()
    scene = {"type": "scene"}
    for sid, (V, F, N, two) in meshes.items():
        path = str(Path(tmp.name) / f"{sid}.ply")
        S._ply(path, V, F, N)
        bsdf = dict(type="diffuse", reflectance=dict(type="rgb", value=[.5, .5, .5]))
        scene[sid] = dict(type="ply", id=sid, filename=path, face_normals=N is None,
                          bsdf=dict(type="twosided", material=bsdf) if two else bsdf)
    width, height = (int(v) for v in d["film"])
    scene["sensor"] = dict(type="perspective", fov=float(d["sensor_fov"]), to_world=mi.ScalarTransform4f(d["sensor_to_world"].tolist()),
                           film=dict(type="hdrfilm", width=width, height=height, rfilter=dict(type="box")))
    t0 = time.time()
    scene = mi.load_dict(scene)
    out = dict(shapes=len(meshes), triangles=int(sum(len(m[1]) for m in meshes.values())), scene_load_s=time.time() - t0,
               patch_size=SCENE_PATCH, film=[width, height], arms={})
    for arm, options in (("M0", IMPORTED), ("C", CANDIDATE)):
        t0 = sync()
        adapter = MeshSceneAdapter(scene, SCENE_PATCH, mesh=options)
        t1 = sync()
        car = SurfaceCarrier(adapter.specs, device=DEV)
        t2 = sync()
        row = dict(patches=int(car.NP), specs_s=t1 - t0, carrier_s=t2 - t1, identity=car.identity,
                   per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                   two_sided=[s.shape_id for s in car.specs if s.two_sided])
        t = node_correspondence(car, 5)
        t3 = sync()
        row.update(correspondence_s=t3 - t2, members=int(len(t["patch"])), groups=int(t["group"].max()) + 1,
                   boundary_nodes=int(car.NP * 16), open_edges=[int(len(o[0])) for o in t["open"]])
        mass = car.node_mass(5)
        centroid = car.node_centroid(5) if hasattr(car, "node_centroid") else None
        t4 = sync()
        row["node_mass_s"] = t4 - t3
        row["chart_bytes"] = int(sum(getattr(c[0], k).numel() * getattr(c[0], k).element_size() for c in car._charts.values()
                                     for k in CHART_TENSORS if hasattr(c[0], k)))
        row["correspondence_bytes"] = int(sum(v.numel() * v.element_size() for v in (t["patch"], t["node"], t["group"], t["measure"]))
                                          + sum(x.numel() * x.element_size() for o in t["open"] for x in o))
        area = car.patch_area
        row["area"] = dict(total=float(area.sum()), min=float(area.min()), median=float(area.median()), max=float(area.max()),
                           below_1_percent=int((area < 0.01 * SCENE_PATCH ** 2).sum()))
        # (b) camera hits: address with the triangle index, map back
        _, srf, x, wt, prim, counts = S.camera_hits(adapter, 141300, 4)
        hits = dict(counts)
        for label, pr in (("with triangle", prim), ("by point", None)):
            ta = sync()
            worst = []
            n_ok = 0
            for s in range(0, len(srf), 1 << 20):
                sl = slice(s, s + (1 << 20))
                patch, bins, q, _ = car.address(srf[sl], x[sl], wt[sl], None if pr is None else pr[sl])
                back, _, _ = car.rays(patch, bins, q)
                dist = torch.linalg.norm(back - x[sl], dim=-1)
                size = torch.tensor([s_.patch_size for s_ in car.specs], dtype=DT, device=DEV)[srf[sl]]
                good = (dist <= 1e-3 * size) & (car.patch_surface[patch] == srf[sl])
                n_ok += int(good.sum())
                worst.append(dist / size)
            tb = sync()
            rel = torch.cat(worst)
            hits[label] = dict(maps_back=n_ok / len(srf), p999=float(rel.quantile(0.999) if len(rel) < 16_000_000 else rel[:16_000_000].quantile(0.999)),
                               max=float(rel.max()), seconds=tb - ta)
        # address rate on its own (no map back)
        n = min(len(srf), 1 << 20)
        for label, pr in (("with triangle", prim), ("by point", None)):
            ta = sync()
            car.address(srf[:n], x[:n], wt[:n], None if pr is None else pr[:n])
            hits[label]["addresses_per_s"] = n / (sync() - ta)
        row["camera_hits"] = hits
        maps = S.camera_maps(adapter, car)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(args.out) / f"lr3_scene_maps_{arm}.npz", **maps)
        out["arms"][arm] = row
        print(arm, json.dumps({k: v for k, v in row.items() if k not in ("identity", "per_surface")}), flush=True)
        del car, adapter, t, mass, centroid
        torch.cuda.empty_cache()
    out["R5_ratio"] = out["arms"]["C"]["patches"] / out["arms"]["M0"]["patches"]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "lr3_scene.json").write_text(json.dumps(out, indent=1))


def objects_part(args):
    """Writes lr3_objects.json (updated after every arm) and lr3_object_maps_<object>_<arm>.npz."""
    import run_fixtures as RF
    import repr141 as R
    d, meshes = load(args.cache)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "lr3_objects.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for k, (sid, size) in enumerate(OBJECTS.items()):
        if args.objects and sid not in args.objects.split(","):
            continue
        V, F, N = centred(meshes[sid])
        extent = float(np.abs(V).max())
        fx = dict(surfaces=[(sid, (V, F, N), False)], size=size, scale=1.0, extent=extent)
        base = np.eye(4)
        row = out.setdefault(sid, {})
        row.update(triangles=int(len(F)), patch_size=size, extent=extent, size=[float(v) for v in V.max(0) - V.min(0)])
        for arm, options in (("C", CANDIDATE), ("M0", IMPORTED)):
            if arm in row:
                continue
            t0 = time.time()
            car = RF.build(fx, base, options)
            r = dict(patches=int(car.NP), build_s=time.time() - t0, seconds={})
            rel = (car.patch_area / size ** 2).cpu().numpy()             # patch area over the nominal cell face
            r["area_over_nominal"] = dict(quantiles=[float(v) for v in np.quantile(rel, [0, .05, .25, .5, .75, 1])],
                                          below_1pct=int((rel < 0.01).sum()))
            checks = [("C2", lambda: RF.round_trip(car)), ("C3", lambda: RF.area_check(car)), ("C4", lambda: RF.measure_check(car)),
                      ("C5", lambda: RF.rigid_check(fx, options, base, np.random.default_rng([14100, k]), n=200_000)),
                      ("C7", lambda: RF.ownership(sid, fx, car)), ("C8", lambda: RF.representation(fx, car))]
            for key, run in checks:
                t1 = time.time()
                r[key] = run()
                r["seconds"][key] = round(time.time() - t1, 2)
                print("  ", sid, arm, key, r["seconds"][key], "s", flush=True)
            # reviewer maps: partition, chart coordinates, frames and the read field, three views
            t1 = time.time()
            frame = R.Frame(car, 0, extent)
            field = R.project(car, frame, R.smooth_field)
            fields = {"L": field} if arm == "M0" else {"A": R.assembled_copy(field), "R": R.assembled_copy(field, reconstruct=True)}
            patches = torch.arange(car.NP, device=DEV)
            maps = {}
            for view, (direction, up) in VIEWS.items():
                m = R.view_maps(fields, frame, R.smooth_field, patches, direction, up, extent * 1.08, resolution=args.view_resolution)
                for name, v in m.items():
                    maps[f"{view}|{name}"] = v.astype(np.float32) if v.dtype != np.int64 else v.astype(np.int32)
            np.savez_compressed(out_dir / f"lr3_object_maps_{sid}_{arm}.npz", **maps)
            r["seconds"]["maps"] = round(time.time() - t1, 2)
            row[arm] = r
            path.write_text(json.dumps(out, indent=1))
            print(sid, arm, json.dumps({kk: vv for kk, vv in r.items() if kk in ("patches", "build_s", "seconds")}), flush=True)
            del car, field, fields
            torch.cuda.empty_cache()


VIEWS = {"front": ((0, 0, 1), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, -1)), "corner": ((1, 1, 1), (0, 1, 0))}
T_ARMS = {"M0": ("imported", ("L", "A")), "C": ("candidate", ("L", "A", "R"))}
T_SIZES = dict(cushion=0.125, cube=0.35)


def transport_part(args):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scene141 as S
    import run_transport as T
    from fixtures141 import rotation
    d, meshes = load(args.cache)
    V, F, N = centred(meshes["Cushions_0001"])
    objects = dict(cushion=(V, F, N), cube=S.cube_mesh(S.CUBE))
    # the cushion keeps its size; its up axis (y in LR3) is turned to the room's z
    poses = {"rest": dict(cushion=S.pose(rotation((1, 0, 0), np.pi / 2), (-0.35, -0.2, 0.8)), cube=S.POSES["rest"]["cube"])}

    def fixture(kind, pose, sizes, carry):
        return S.Fixture(kind, pose, sizes=T_SIZES, resolution=args.resolution, meshes=objects, poses=poses, carry=carry)
    T.ARMS = {name: (kind, T_SIZES, readouts) for name, (kind, readouts) in T_ARMS.items()}
    todo = [("reference", "mesh", "rest", seed) for seed in T.REFERENCE_SEEDS]
    todo += [("state", arm, "rest", seed) for arm in T_ARMS for seed in T.STATE_SEEDS]
    todo += [("maps", arm, "rest", 0) for arm in T_ARMS]

    def map_fixture(kind, pose, sizes, carry):
        return S.Fixture(kind, pose, sizes=T_SIZES, resolution=args.map_resolution, meshes=objects, poses=poses, carry=carry)
    T.run(todo, args, dict(state=lambda *a: T.state_unit(*a, fixture=fixture), reference=lambda *a: T.reference_unit(*a, fixture=fixture),
                           maps=lambda *a: T.maps_unit(*a, fixture=map_fixture)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("scene", "objects", "transport"))
    ap.add_argument("--cache", required=True)
    import run_transport
    args = run_transport.options(ap).parse_args() if "transport" in sys.argv[1:2] else None
    if args is None:
        ap.add_argument("--out", required=True)
        ap.add_argument("--objects", default="", help="comma-separated object ids (default: all)")
        ap.add_argument("--view-resolution", type=int, default=384)
        args = ap.parse_args()
    dict(scene=scene_part, objects=objects_part, transport=transport_part)[args.part](args)
