"""WL141A (brief 3A): what the asset UVs of the cached scenes are like, for the construction of transport charts.

    python uv_audit.py OUT_DIR [scene ...]

Per mesh: whether it has UVs, how they are cut into islands, degenerate and folded UV triangles, mirrored islands,
tiling, stretch relative to the mean metric of the island, overlap in the UV plane, and where the UV seams lie
(on a physical boundary of the surface or across a smooth part). The last columns are what the atlas rules of
coflo.geometry.atlas keep, and why the rest is left out. All shares are shares of surface area.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coflo.geometry.atlas import (AtlasOptions, REASONS, components, overlap_fraction, topology, uv_jacobian, zones,
                                   _relative_stretch, _sqrt2, _uv_charts)
from assets141a import Scene

PATCH = 0.25          # the patch size the rules of the atlas are applied at (the scene patch size of E4)


def wq(x, w, qs):
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return [float(x[order][min(np.searchsorted(c, q * c[-1]), len(x) - 1)]) for q in qs]


def audit_mesh(m, options):
    V, F, N, UV = m["V"], m["F"], m["N"], m["UV"]
    top = zones(topology(V, F, N, UV, options), PATCH, options)
    good, area, T = top["good"], top["area"], top["T"]
    A = float(area[good].sum())
    row = dict(id=m["id"], triangles=int(T), area=A, normals=N is not None, uv=UV is not None,
               border_edges=top["border_edges"], nonmanifold_edges=top["nonmanifold_edges"])
    phys_len = float(top["e_len"][top["e_physical"]].sum())
    row["physical_edge_length"] = phys_len
    if UV is None:
        row.update(kept=0.0, reasons={"no_uv": 1.0})
        return row
    jac = uv_jacobian(top)
    ok = jac["ok"]
    uvt = UV[F[good]].reshape(-1, 2)
    row["uv_min"], row["uv_max"] = uvt.min(0).tolist(), uvt.max(0).tolist()
    row["tiled"] = bool((uvt.min(0) < -1e-6).any() or (uvt.max(0) > 1 + 1e-6).any())
    row["degenerate"] = float(area[good & ~ok].sum()) / A
    t1, t2 = top["e_t1"], top["e_t2"]
    join = top["e_uv_cont"] & ok[t1] & ok[t2]
    island = components(T, t1[join], t2[join])
    w = np.where(ok, area, 0.0)
    ia = np.bincount(island, weights=w, minlength=T)
    pos = np.bincount(island, weights=w * (jac["det"] > 0), minlength=T)
    ids = np.nonzero(ia > 0)[0]
    row["islands"] = int(len(ids))
    share = pos[ids] / ia[ids]
    row["mirrored"] = float(ia[ids][share < 0.001].sum()) / A              # whole island with the other orientation
    row["folded"] = float(ia[ids][(share >= 0.001) & (share <= 0.999)].sum()) / A   # both orientations in one island
    row["island_area_median"] = float(np.median(ia[ids])) if len(ids) else 0.0
    row["island_area_max_share"] = float(ia[ids].max()) / A if len(ids) else 0.0
    tot = np.maximum(ia, 1e-300)
    G = np.stack([np.bincount(island, weights=w * jac["g"][:, k], minlength=T) / tot for k in range(3)], 1)
    G[ia <= 0] = (1.0, 0.0, 1.0)
    _, Si = _sqrt2(G)
    aniso, scale = _relative_stretch(jac["g"], Si[island])
    r = np.nonzero(ok)[0]
    if len(r):
        row["anisotropy_p50_p95_p99"] = wq(aniso[r], area[r], (0.5, 0.95, 0.99))
        row["scale_p01_p50_p99"] = wq(scale[r], area[r], (0.01, 0.5, 0.99))
        row["overlap_all"] = overlap_fraction(UV[F[r]])
        order = r[np.argsort(island[r], kind="stable")]
        b = np.nonzero(np.concatenate(([True], island[order][1:] != island[order][:-1], [True])))[0]
        over = 0.0
        for s, e in zip(b[:-1], b[1:]):
            if e - s >= 16 and overlap_fraction(UV[F[order[s:e]]]) > options.max_overlap:
                over += float(area[order[s:e]].sum())
        row["self_overlapping_islands"] = over / A
    seam = ~top["e_uv_cont"]
    seam_len = float(top["e_len"][seam].sum())
    row["seam_length"] = seam_len
    row["seam_on_smooth"] = float(top["e_len"][seam & ~top["e_physical"]].sum()) / max(seam_len, 1e-300)
    row["physical_without_seam"] = float(top["e_len"][top["e_physical"] & ~seam].sum()) / max(phys_len, 1e-300)
    label, _, reason, whole, _ = _uv_charts(top, options, PATCH)
    row["kept"] = float(area[label >= 0].sum()) / A
    row["kept_whole_island"] = float(area[(label >= 0) & whole].sum()) / A
    row["uv_charts"] = int(len(np.unique(label[label >= 0])))
    row["reasons"] = {REASONS[k]: float(area[good & (reason == k)].sum()) / A for k in range(len(REASONS))
                      if float(area[good & (reason == k)].sum()) > 0}
    return row


def main(out, names):
    out.mkdir(parents=True, exist_ok=True)
    options = AtlasOptions()
    result = {}
    for name in names:
        t0 = time.time()
        scene = Scene(name)
        rows = [audit_mesh(m, options) for m in scene.meshes()]
        A = sum(r["area"] for r in rows)
        with_uv = [r for r in rows if r["uv"]]
        Au = sum(r["area"] for r in with_uv)
        share = lambda key: sum(r["area"] * r.get(key, 0.0) for r in with_uv) / max(Au, 1e-300)
        reasons = {}
        for r in rows:
            for k, v in r["reasons"].items():
                reasons[k] = reasons.get(k, 0.0) + v * r["area"] / A
        total = dict(meshes=len(rows), meshes_with_uv=len(with_uv), triangles=sum(r["triangles"] for r in rows), area=A,
                     area_with_uv=Au / A, tiled_meshes=sum(1 for r in with_uv if r["tiled"]),
                     islands=sum(r.get("islands", 0) for r in with_uv), degenerate=share("degenerate"),
                     mirrored=share("mirrored"), folded=share("folded"), self_overlapping_islands=share("self_overlapping_islands"),
                     seam_on_smooth=sum(r["seam_length"] * r["seam_on_smooth"] for r in with_uv) / max(sum(r["seam_length"] for r in with_uv), 1e-300),
                     kept=sum(r["area"] * r["kept"] for r in rows) / A,
                     kept_whole_island=sum(r["area"] * r.get("kept_whole_island", 0.0) for r in rows) / A, reasons=reasons,
                     seconds=time.time() - t0)
        result[name] = dict(total=total, meshes=rows)
        print(f"== {name}: {total['meshes']} meshes ({total['meshes_with_uv']} with UV), {total['triangles']} triangles, "
              f"area with UV {100 * total['area_with_uv']:.1f} %, islands {total['islands']}, {total['seconds']:.1f} s")
        print("   shares of the area with UV: degenerate %.2f %%, mirrored %.1f %%, folded %.2f %%, self-overlapping islands %.2f %%"
              % tuple(100 * total[k] for k in ("degenerate", "mirrored", "folded", "self_overlapping_islands")))
        print("   seam length on smooth surface %.1f %%; kept by the atlas rules %.1f %% of all area (whole islands %.1f %%); reasons %s"
              % (100 * total["seam_on_smooth"], 100 * total["kept"], 100 * total["kept_whole_island"],
                 {k: round(100 * v, 2) for k, v in reasons.items()}))
        for r in sorted(rows, key=lambda r: -r["area"])[:12]:
            if not r["uv"]:
                print(f"   {r['id'][:28]:28s} area {r['area']:8.3f} tris {r['triangles']:7d} no UV")
                continue
            if "anisotropy_p50_p95_p99" not in r:
                print(f"   {r['id'][:28]:28s} area {r['area']:8.3f} tris {r['triangles']:7d} UV degenerate everywhere")
                continue
            print(f"   {r['id'][:28]:28s} area {r['area']:8.3f} tris {r['triangles']:7d} isl {r['islands']:5d} tiled {int(r['tiled'])} "
                  f"aniso p95 {r['anisotropy_p50_p95_p99'][1]:5.2f} scale p01/p99 {r['scale_p01_p50_p99'][0]:.2f}/{r['scale_p01_p50_p99'][2]:.2f} "
                  f"overlap {100 * r['overlap_all']:5.1f} % seam-smooth {100 * r['seam_on_smooth']:5.1f} % kept {100 * r['kept']:5.1f} %")
    json.dump(result, open(out / "uv_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or ["lr3", "bmw27", "spaceship"])
