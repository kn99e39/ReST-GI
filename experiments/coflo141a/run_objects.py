"""WL141A E2 / E3: the sphere witness and the real meshes (protocol section of the worklog).

    python run_objects.py sphere --out DIR                 writes sphere.json, sphere_maps.npz
    python run_objects.py objects --out DIR [--objects a,b] [--arms U,C]
                                                           writes objects.json (updated after every arm; arms already
                                                           there are kept) and object_maps_<object>_<arm>.npz

The contract checks run on the atlas arms U and G (criterion O1); the view maps of the figures are written for C, U,
Um and Cm.

Arms: M0 imported mesh carrier (lumped readout, as received), C the WL141 candidate, U the atlas with the asset UV,
G the atlas without it, Um the atlas at the patch size whose patch count is closest to that of C, Cm the WL141
candidate at the patch size whose patch count is closest to that of U (lib141a.matched_size). C, U, G, Um and Cm are
read with the same readout R (assembled, with the edge reconstruction).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import lib141a as L
import controls141a as K
from lib141a import RF, R
from assets141a import Scene
import fixtures141 as X
import run_repr as RR

OBJECTS = {                       # name -> (scene, mesh id, patch size)
    "cushion": ("lr3", "Cushions_0001", 0.125),
    "sofa": ("lr3", "Sofa_0001", 0.25),
    "car_shell": ("bmw27", "carShell__00__CarShellNew", 0.25),
}
VIEWS = {"front": ((0, 0, 1), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, -1)), "corner": ((1, 1, 1), (0, 1, 0))}


def centred(m):
    V = m["V"] - 0.5 * (m["V"].min(0) + m["V"].max(0))
    return V, m["F"], m["N"], m["UV"]


def chart_bytes(car):
    total = 0
    for chart, _ in car._charts.values():
        for v in vars(chart).values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return int(total)


def sphere_part(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ico = X.icosphere(args.level, RR.RADIUS) + (None,)
    lat = K.uv_sphere(RR.RADIUS, 64, 128)
    prim = RR.POSE.copy()
    prim[:3, :3] = prim[:3, :3] * RR.RADIUS
    flat = lambda m: tuple(m.reshape(-1).tolist())
    mesh = lambda data, size, opt: L.SurfaceCarrier([L.SurfaceSpec("s", "mesh", flat(RR.POSE), size, L.MeshData(*data), **opt)], device=L.DEV)
    arms = [("P0", "primitive 12 x 6", lambda: L.SurfaceCarrier([L.SurfaceSpec("s", "sphere", flat(prim), 0.27)], device=L.DEV), ("A",), 1.0)]
    for tag, size in (("54", 1 / 3), ("96", 0.25)):
        arms += [(f"C-{tag}", f"WL141 candidate, patch {size:.3g}", lambda size=size: mesh(ico, size, L.CANDIDATE), ("R",), RR.RADIUS),
                 (f"G-{tag}", f"atlas, no UV, patch {size:.3g}", lambda size=size: mesh(ico, size, L.ATLAS), ("R",), RR.RADIUS),
                 (f"U-{tag}", f"atlas, lat-long UV, patch {size:.3g}", lambda size=size: mesh(lat, size, L.ATLAS), ("R",), RR.RADIUS)]
    centres = torch.as_tensor(X.icosphere(4, 1.0)[0], dtype=L.DT, device=L.DEV)
    results, maps = {}, {}
    for key, label, make, readouts, scale in arms:
        t0 = time.time()
        car = make()
        frame = R.Frame(car, 0, scale)
        row = dict(label=label, patches=int(car.NP), build_s=round(time.time() - t0, 2), fields={})
        if key != "P0":
            row["quality"] = L.quality(car, 1 / 3 if key.endswith("54") else 0.25)
        for name, f in L.FIELDS.items():
            field = R.project(car, frame, f)
            entry, fields = {}, {}
            for ro in readouts:
                fld = field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")
                entry[ro] = RR.evaluate(fld, frame, f, centres)
                entry[ro]["flux_ratio"] = float(fld.values.sum() / field.values.sum())
                fields[ro] = fld
            row["fields"][name] = entry
            if name == "A":
                patches = torch.arange(car.NP, device=L.DEV)
                for view, (direction, up) in RR.VIEWS.items():
                    m = R.view_maps(fields, frame, f, patches, direction, up, scale * 1.08, per_patch=128)
                    for k, v in m.items():
                        maps[f"{key}|{view}|{k}"] = v.astype(np.float32) if v.dtype != np.int64 else v.astype(np.int32)
            del field, fields
            torch.cuda.empty_cache()
        results[key] = row
        print(key, row["patches"], json.dumps({n: {ro: {k: round(v, 5) for k, v in e[ro].items() if isinstance(v, float)} for ro in readouts}
                                               for n, e in row["fields"].items()}), flush=True)
        (out_dir / "sphere.json").write_text(json.dumps(results, indent=1))
        del car
    np.savez_compressed(out_dir / "sphere_maps.npz", **maps)


def run_arm(name, arm, options, size, mesh, extent, readouts, k, out_dir, args, contract=True, views=True):
    fx = dict(surfaces=[(name, mesh, False)], size=size, scale=1.0, extent=extent)
    base = np.eye(4)
    torch.cuda.synchronize()
    t0 = time.time()
    car = L.build(fx, base, options)
    torch.cuda.synchronize()
    r = dict(patch_size=size, patches=int(car.NP), build_s=round(time.time() - t0, 2), chart_bytes=chart_bytes(car), seconds={})
    t1 = time.time()
    r["quality"] = L.quality(car, size)
    r["seconds"]["quality"] = round(time.time() - t1, 1)
    if contract:
        t1 = time.time()
        r["contract"] = L.contract(fx, car, options, base, np.random.default_rng([14120, k]), rigid_n=200_000, measure_n=500_000)
        r["seconds"]["contract"] = round(time.time() - t1, 1)
    t1 = time.time()
    r["witness"] = {}
    fields = frame = None
    lean = getattr(args, "lean", False)
    # Amendment 1 (memory only): field B first and one readout at a time, so the fields kept for the views (field A) are
    # not resident while another field is evaluated
    for fname, f in (list(L.FIELDS.items())[::-1] if lean else L.FIELDS.items()):
        w, fl, fr = L.witness(car, fx, f, readouts, keep="last" if lean else "all")
        r["witness"][fname] = w
        if fname == "A":
            fields, frame = fl, fr
        else:
            del fl
        torch.cuda.empty_cache()
    r["seconds"]["witness"] = round(time.time() - t1, 1)
    t1 = time.time()
    maps = {}
    patches = torch.arange(car.NP, device=L.DEV)
    shown = {readouts[-1]: fields[readouts[-1]]}
    for view, (direction, up) in (VIEWS.items() if views else ()):
        m = R.view_maps(shown, frame, R.smooth_field, patches, direction, up, extent * 1.08, resolution=args.view_resolution)
        for key, v in m.items():
            maps[f"{view}|{'read' if key == readouts[-1] else key}"] = v.astype(np.float32) if v.dtype != np.int64 else v.astype(np.int32)
    for key, v in L.patch_maps(car).items():
        maps[f"patch|{key}"] = v
    chart = L.chart_of(car)
    if isinstance(chart, L.AtlasChart):                         # the transport chart of every triangle, for the UV figure
        maps["tri|ab"] = chart.tri_ab.cpu().numpy().astype(np.float32)
        maps["tri|chart"] = chart.tri_chart.cpu().numpy().astype(np.int32)
        maps["tri|kind"] = chart.tri_kind.cpu().numpy().astype(np.int8)
        maps["tri|reason"] = chart.tri_reason.cpu().numpy().astype(np.int8)
        maps["tri|curved"] = chart.tri_curved.cpu().numpy()
        maps["tri|patch"] = np.full(chart.triangles, -1, np.int32)
        maps["tri|patch"][chart.t_parent.cpu().numpy()] = chart.t_patch.cpu().numpy()       # one of the patches of a triangle
    np.savez_compressed(out_dir / f"object_maps_{name}_{arm}.npz", **maps)
    r["seconds"]["maps"] = round(time.time() - t1, 1)
    del car, fields
    torch.cuda.empty_cache()
    return r


def objects_part(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "objects.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    scenes = {}
    for k, (name, (scene, sid, size)) in enumerate(OBJECTS.items()):
        if args.objects and name not in args.objects.split(","):
            continue
        sc = scenes.setdefault(scene, Scene(scene))
        mesh = centred(sc.mesh(sid))
        extent = float(np.abs(mesh[0]).max())
        row = out.setdefault(name, {})
        row.update(scene=scene, mesh=sid, triangles=int(len(mesh[1])), patch_size=size, extent=extent,
                   size=[float(v) for v in mesh[0].max(0) - mesh[0].min(0)], has_uv=mesh[3] is not None, has_normals=mesh[2] is not None)
        arms = [("M0", L.IMPORTED, size, ("L",)), ("C", L.CANDIDATE, size, ("A", "R")), ("U", L.ATLAS, size, ("A", "R"))]
        if mesh[3] is not None:
            arms.append(("G", L.ATLAS_GEO, size, ("A", "R")))
        for arm, options, s, readouts in arms:
            if arm in row or (args.arms and arm not in args.arms.split(",")):
                continue
            row[arm] = run_arm(name, arm, options, s, mesh, extent, readouts, k, out_dir, args, contract=arm in ("U", "G"),
                               views=arm in ("C", "U"))
            path.write_text(json.dumps(out, indent=1))
            print(name, arm, "patches", row[arm]["patches"], "edge rms %.4f" % row[arm]["witness"]["A"][readouts[-1]]["edge_rms"],
                  "rms %.4f" % row[arm]["witness"]["A"][readouts[-1]]["rms"], row[arm]["seconds"], flush=True)
        # matched patch counts
        if "C" in row and "U" in row and not args.arms:
            for arm, options, target in (("Um", L.ATLAS, row["C"]["patches"]), ("Cm", L.CANDIDATE, row["U"]["patches"])):
                if arm in row:
                    continue
                t0 = time.time()
                s, n, counts = L.matched_size([mesh], size, options, target)
                r = run_arm(name, arm, options, s, mesh, extent, ("R",), k, out_dir, args, contract=False)
                r["matched"] = dict(target=target, ladder={f"{a:.6g}": b for a, b in counts.items()}, search_s=round(time.time() - t0, 1))
                row[arm] = r
                path.write_text(json.dumps(out, indent=1))
                print(name, arm, "size %.4f" % s, "patches", r["patches"], "target", target,
                      "edge rms %.4f" % r["witness"]["A"]["R"]["edge_rms"], "rms %.4f" % r["witness"]["A"]["R"]["rms"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("sphere", "objects"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--objects", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--view-resolution", type=int, default=256)
    ap.add_argument("--lean", action="store_true", help="Amendment 1: memory-lean order of the witness (same numbers)")
    args = ap.parse_args()
    dict(sphere=sphere_part, objects=objects_part)[args.part](args)
