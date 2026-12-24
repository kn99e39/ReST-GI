"""WL141A E4: whole scenes on the carrier (protocol section of the worklog). Reads the arrays of mesh_cache.py.

    python run_scene.py --scene lr3 --out DIR        writes scene_<name>.json and scene_maps_<name>_<arm>.npz

Arms C (WL141 candidate) and U (atlas), every mesh at one patch size. Per arm: patch counts, construction time, chart
and correspondence memory, patch support, the camera-hit round trip, the addressing rate and the cost of a rigid edit.
The scene file is not edited: shapes are rebuilt from the cached vertex arrays with diffuse stand-in materials, which the
carrier never reads; the atlas arm gets the texture coordinates of the cache.
"""
import argparse, json, sys, tempfile, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
import lib141a as L
from lib141a import RF
from assets141a import Scene

SCENE_PATCH = 0.25
ARMS = (("C", L.CANDIDATE), ("U", L.ATLAS))
DEV, DT = L.DEV, L.DT


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def tensor_bytes(obj):
    return int(sum(v.numel() * v.element_size() for v in vars(obj).values() if torch.is_tensor(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scene141 as S
    from coflo.geometry.mesh import MeshData
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.transport.readout import node_correspondence
    sc = Scene(args.scene)
    meshes = {m["id"]: m for m in sc.meshes()}
    tmp = tempfile.TemporaryDirectory()
    scene = {"type": "scene"}
    for k, (sid, m) in enumerate(meshes.items()):
        path = str(Path(tmp.name) / f"m{k}.ply")
        S._ply(path, m["V"], m["F"], m["N"])
        bsdf = dict(type="diffuse", reflectance=dict(type="rgb", value=[.5, .5, .5]))
        scene[f"m{k}"] = dict(type="ply", id=sid, filename=path, face_normals=m["N"] is None,
                              bsdf=dict(type="twosided", material=bsdf) if m["two"] else bsdf)
    d = sc.data
    width, height = (int(v) for v in d["film"])
    scene["sensor"] = dict(type="perspective", fov=float(d["sensor_fov"]), to_world=mi.ScalarTransform4f(d["sensor_to_world"].tolist()),
                           film=dict(type="hdrfilm", width=width, height=height, rfilter=dict(type="box")))
    scene = mi.load_dict(scene)
    out = dict(scene=args.scene, shapes=len(meshes), triangles=int(sum(len(m["F"]) for m in meshes.values())),
               with_uv=int(sum(m["UV"] is not None for m in meshes.values())), with_normals=int(sum(m["N"] is not None for m in meshes.values())),
               patch_size=SCENE_PATCH, film=[width, height], arms={})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    eye = tuple(np.eye(4).reshape(-1).tolist())
    for arm, options in ARMS:
        adapter = MeshSceneAdapter(scene, SCENE_PATCH, mesh=L.CANDIDATE)
        t0 = sync()
        specs = []
        for spec in adapter.specs:                          # the meshes of the cache, in the frame they were loaded in
            m = meshes[spec.shape_id]
            data = MeshData(m["V"], m["F"], m["N"], m["UV"]) if arm == "U" else MeshData(m["V"], m["F"], m["N"])
            specs.append(SurfaceSpec(spec.shape_id, "mesh", eye, spec.patch_size, data, two_sided=spec.two_sided, **options))
        adapter.specs = specs
        car = SurfaceCarrier(specs, device=DEV)
        t1 = sync()
        row = dict(patches=int(car.NP), carrier_s=t1 - t0, identity=car.identity,
                   per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)})
        t = node_correspondence(car, 5)
        t2 = sync()
        row.update(correspondence_s=t2 - t1, members=int(len(t["patch"])), groups=int(t["group"].max()) + 1 if len(t["group"]) else 0,
                   boundary_nodes=int(car.NP * 16), open_edges=[int(len(o[0])) for o in t["open"]])
        row["chart_bytes"] = int(sum(tensor_bytes(c[0]) for c in car._charts.values()))
        row["correspondence_bytes"] = int(sum(v.numel() * v.element_size() for v in (t["patch"], t["node"], t["group"], t["measure"]))
                                          + sum(x.numel() * x.element_size() for o in t["open"] for x in o))
        area = car.patch_area / SCENE_PATCH ** 2
        row["support"] = dict(total_area=float(car.patch_area.sum()), min=float(area.min()), p10=float(area.quantile(0.1)),
                              median=float(area.median()), max=float(area.max()), below_1_percent=int((area < 0.01).sum()),
                              below_10_percent=int((area < 0.10).sum()))
        try:
            row["several_pieces"] = int((torch.as_tensor(RF.piece_counts(car)) > 1).sum())
        except Exception as error:                           # reported, not hidden
            row["several_pieces_error"] = str(error)
        if arm == "U":
            kinds, reasons, merged, packed, charts = {}, {}, 0, 0, 0
            for chart, _ in car._charts.values():
                rep = getattr(chart, "report", None)
                if rep is None:
                    continue
                for k, v in rep["area_by_kind"].items():
                    kinds[k] = kinds.get(k, 0.0) + v
                for k, v in rep["area_by_reason"].items():
                    reasons[k] = reasons.get(k, 0.0) + v
                merged, packed, charts = merged + rep["merged_parts"], packed + rep["packed_charts"], charts + rep["charts"]
            row["atlas"] = dict(area_by_kind=kinds, area_by_reason=reasons, merged_parts=merged, packed_charts=packed, charts=charts)
        # camera hits: address with the triangle index and by point, map back
        _, srf, x, wt, prim, counts = S.camera_hits(adapter, 141300, 4)
        hits = dict(counts)
        size = torch.tensor([s_.patch_size for s_ in car.specs], dtype=DT, device=DEV)
        for label, pr in (("with triangle", prim), ("by point", None)):
            ta = sync()
            worst, n_ok = [], 0
            for s in range(0, len(srf), 1 << 20):
                sl = slice(s, s + (1 << 20))
                patch, bins, q, _ = car.address(srf[sl], x[sl], wt[sl], None if pr is None else pr[sl])
                back, _, _ = car.rays(patch, bins, q)
                dist = torch.linalg.norm(back - x[sl], dim=-1)
                good = (dist <= 1e-3 * size[srf[sl]]) & (car.patch_surface[patch] == srf[sl])
                n_ok += int(good.sum())
                worst.append(dist / size[srf[sl]])
            tb = sync()
            rel = torch.cat(worst)[:16_000_000]
            hits[label] = dict(maps_back=n_ok / len(srf), p999=float(rel.quantile(0.999)), max=float(rel.max()), seconds=tb - ta)
        n = min(len(srf), 1 << 20)
        for label, pr in (("with triangle", prim), ("by point", None)):
            ta = sync()
            car.address(srf[:n], x[:n], wt[:n], None if pr is None else pr[:n])
            hits[label]["addresses_per_s"] = n / (sync() - ta)
        row["camera_hits"] = hits
        maps = S.camera_maps(adapter, car)
        np.savez_compressed(out_dir / f"scene_maps_{args.scene}_{arm}.npz", **maps)
        # a rigid edit of the largest object: time, identity and correspondence tables
        big = max(range(len(car.specs)), key=lambda i: int((car.patch_surface == i).sum()))
        before = {k: t[k].clone() for k in ("patch", "node", "group")}
        pose = np.eye(4)
        pose[:3, :3] = RF.random_pose(np.random.default_rng(141400), 1.0)[:3, :3]
        pose[:3, 3] = (0.3, -0.2, 0.1)
        ta = sync()
        car.set_pose(car.specs[big].shape_id, pose)
        tb = sync()
        car.__dict__.pop("_node_correspondence", None)
        after = node_correspondence(car, 5)
        row["edit"] = dict(object=car.specs[big].shape_id, pose_update_s=tb - ta, identity_unchanged=car.identity == row["identity"],
                           patches_unchanged=int(car.NP) == row["patches"],
                           tables_unchanged=bool(all(torch.equal(before[k], after[k]) for k in before)))
        out["arms"][arm] = row
        print(arm, json.dumps({k: v for k, v in row.items() if k not in ("identity", "per_surface")}), flush=True)
        (out_dir / f"scene_{args.scene}.json").write_text(json.dumps(out, indent=1))
        del car, adapter, t, after
        torch.cuda.empty_cache()
    out["patch_ratio_U_over_C"] = out["arms"]["U"]["patches"] / out["arms"]["C"]["patches"]
    (out_dir / f"scene_{args.scene}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
