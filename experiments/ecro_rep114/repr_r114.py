"""WL114 post hoc descriptive attribution (labelled post hoc; decides nothing): representation error of the frozen renderer,
T_ECRO vs T_PHYSICAL, on every view with a physical reference, against the reconstruction error of the strongest conventional
arm at 4 spp (realization mean), per ROI. Debiased by both reference variances.

python repr_r114.py      -> OUT/analysis/repr_vs_recon.json
"""
import json
import math

import numpy as np

import common_r114 as C
import eval_r114 as EV
import views_r114 as VW

ROIS = ("primary", "contact", "sss_interior", "silhouette", "texture_boundary", "shadow")


def main():
    V = VW.load()
    an = C.read(C.OUT / "analysis" / "analysis.json")
    X = an["baseline"]["strongest"]
    out = {"strongest": X, "views": {}}
    for tag, v in sorted(V.items(), key=lambda kv: kv[1]["index"]):
        ph = EV.load_phys(tag)
        it = C.OUT / "eval" / "CAR1" / f"{tag}_spp4.json"
        if ph is None or not it.exists():
            continue
        r = json.loads(it.read_text(encoding="utf-8"))
        with np.load(C.OUT / "refs" / "CAR1" / f"{tag}.npz") as z:
            m, var = z["mean"].astype(np.float64), z["var"].astype(np.float64)
        with np.load(C.OUT / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        te = m[0:3] + m[3:6] + m[6:9]
        pm, pv = ph
        hist, cls = C.regions(aux, v["g"], m[0:3] + m[3:6], EV.EDGE_TAU)
        masks = dict(hist)
        masks["shadow"] = (aux["valid_frac"] > 0) & (np.tensordot(C.LUMA, m[0:3], 1) <= EV.SHADOW_FRAC * np.tensordot(C.LUMA, te, 1))
        row = {"cls": v["cls"]}
        for roi in ROIS:
            msk = masks.get(roi)
            if msk is None or msk.sum() < 50:
                continue
            d2 = float(((te - pm) ** 2)[:, msk].mean() - var[12:15][:, msk].mean() - pv[:, msk].mean())
            r2 = float((pm[:, msk] ** 2).mean())
            bias = float(np.tensordot(C.LUMA, te - pm, 1)[msk].mean() / np.tensordot(C.LUMA, pm, 1)[msk].mean())
            xs = []
            for a in r["arms"]:
                if a.split("_r")[0] == X and roi in r["rois"]:
                    mse = np.mean([rep[a]["total"][roi]["mse"] for rep in r["replicates"]]) - r["rois"][roi]["var_ref_total"]
                    xs.append(math.sqrt(max(mse, 0) / r["rois"][roi]["ref2_total"]))
            row[roi] = {"repr_rel_rmse": math.sqrt(max(d2, 0) / r2), "repr_signed_bias": bias, "recon_rel_rmse_4spp": float(np.mean(xs)) if xs else None,
                        "n": int(msk.sum())}
        out["views"][tag] = row
        print(tag, {k: (round(x["repr_rel_rmse"], 4), round(x["recon_rel_rmse_4spp"] or 0, 4)) for k, x in row.items() if k != "cls"}, flush=True)
    C.write(C.OUT / "analysis" / "repr_vs_recon.json", out)


if __name__ == "__main__":
    main()
