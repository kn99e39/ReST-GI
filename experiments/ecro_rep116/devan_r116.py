"""WL116 development analysis (Stage E; descriptive, development views only): per arm and realization, the GM over views of
the replicate-mean debiased MSE ratio against the paired WL115 U_r<k> (same seed, same frames), per ROI and component, with a
t interval over views (views are not training realizations: development direction only), plus beta usage.

python devan_r116.py --scene sss|lr3 [--eval NAME]
"""
import argparse
import math

import numpy as np

import common_r116 as C

ROIS = ("primary", "all", "transport_boundary", "tb_high", "tb_low", "silhouette", "material_boundary", "texture_boundary", "sss_interior",
        "contact", "mixed_coverage", "shadow", "cls_sss_rim", "cls_sss_silhouette", "cls_car_seam", "cls_smooth",
        "cls_texture_boundary", "cls_silhouette", "cls_fine_geometry", "cls_light_boundary", "light_boundary")


def mse_of(it, arm, q, roi):
    """replicate-mean debiased MSE (reference variance subtracted) of one item."""
    r = it["rois"].get(roi)
    if r is None or r["n"] == 0:
        return None
    vals = []
    for rec in it["replicates"]:
        if arm not in rec:
            return None
        m = rec[arm]["total"][roi]["mse"] if q == "total" else rec[arm][q].get(roi)
        if m is None:
            return None
        vals.append(m)
    vr = r[f"var_ref_{q}"]
    return max(float(np.mean(vals)) - vr, 1e-30)


def main(scene, ev):
    d = C.OUT / ev / ("lr3" if scene == "lr3" else "CAR1")
    items = [C.read(p) for p in sorted(d.glob("*.json"))]
    arms = sorted({a for it in items for a in it["arms"] if a != "R0" and not a.startswith("U_r")})
    out = {"items": len(items), "views": sorted({it["tag"] for it in items})}
    res = {}
    for a in arms:
        k = int(a.split("_r")[-1])
        u = f"U_r{k}"
        for q in ("total", "low", "high"):
            for roi in ROIS:
                lr = []
                for it in items:
                    x, y = mse_of(it, a, q, roi), mse_of(it, u, q, roi)
                    if x is not None and y is not None:
                        lr.append(math.log(x / y))
                if len(lr) >= 2:
                    gm, lo, hi, n, sd = C.tstat_interval(lr[:12])
                    gm = math.exp(float(np.mean(lr)))
                    res[f"{a}|{q}|{roi}"] = {"mse_ratio": gm, "lo95_views12": lo, "hi95_views12": hi, "n_views": len(lr)}
    out["vs_U"] = res
    # pairwise between TCK arms of the same realization (T vs G, T vs D)
    pair = {}
    for x, y in (("T", "G"), ("T", "D"), ("G", "D")):
        for a in arms:
            if not a.startswith(x):
                continue
            b = y + a[1:]
            if b not in arms:
                continue
            for q in ("total", "low", "high"):
                for roi in ROIS:
                    lr = []
                    for it in items:
                        p_, r_ = mse_of(it, a, q, roi), mse_of(it, b, q, roi)
                        if p_ is not None and r_ is not None:
                            lr.append(math.log(p_ / r_))
                    if len(lr) >= 2:
                        pair[f"{a}/{b}|{q}|{roi}"] = {"mse_ratio": math.exp(float(np.mean(lr))), "n_views": len(lr)}
    out["pairs"] = pair
    beta = {}
    for it in items:
        for a, rois in it.get("beta", {}).items():
            for roi, v in rois.items():
                beta.setdefault(a, {}).setdefault(roi, []).append(v)
    out["beta"] = {a: {roi: np.mean(np.asarray(v), 0).tolist() for roi, v in rois.items()} for a, rois in beta.items()}
    C.write(C.OUT / "stageE" / f"devan_{scene}_{ev}.json", out)
    for a in arms:
        print(a, {roi: round(res.get(f"{a}|total|{roi}", {}).get("mse_ratio", float("nan")), 3) for roi in ("primary", "transport_boundary", "silhouette", "material_boundary", "texture_boundary", "mixed_coverage", "cls_car_seam", "cls_sss_rim", "cls_texture_boundary", "cls_light_boundary")})
        print("   high", {roi: round(res.get(f"{a}|high|{roi}", {}).get("mse_ratio", float("nan")), 3) for roi in ("all", "transport_boundary", "tb_high")})
    print("DEVAN_DONE", scene, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--eval", default="eval_dev")
    a = ap.parse_args()
    main(a.scene, a.eval)
