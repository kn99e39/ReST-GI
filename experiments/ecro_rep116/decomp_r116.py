"""WL116 descriptive post-analysis (no decision; written after the frozen analysis and labelled as such in the worklog).

From the stored evaluation items (eval_r116 'decomposition' = bias^2 / variance per ROI and component over 8 replicates, and
'beta' = the arm's mean learned beta per (relation, pass, component) on 'all' / transport_boundary / cls_smooth):
  1. bias^2 and variance of every arm family per realization, summed over the qualified decision views at 4 spp, and the
     paired ratios T/U, G/U, D/U, T/G, T/D of each part (GM over the 6 realizations, t interval on the log ratio);
  2. the learned beta of T / G / D per (relation, pass, component) on the decision views, mean over realizations.
Inputs: OUT/eval/CAR1, OUT/eval/lr3, OUT/analysis/analysis.json (qualified views).   -> OUT/analysis/decomp.json

python decomp_r116.py
"""
import json
import math

import numpy as np

import common_r116 as C

REAL = 6
T975 = 2.570581835636314           # t(0.975, df = 5)
ROIS = {"sss": ("primary", "transport_boundary", "tb_high", "tb_low", "silhouette", "texture_boundary", "material_boundary",
                "mixed_coverage", "sss_interior", "cls_car_seam", "cls_sss_rim", "contact", "shadow"),
        "lr3": ("primary", "transport_boundary", "tb_high", "tb_low", "silhouette", "texture_boundary", "fine_geometry",
                "light_boundary", "mixed_coverage", "shadow")}
PASSES, COMPS = 3, ("low", "high")


def load(sub, views, spp=4):
    out = []
    for v in views:
        p = C.OUT / "eval" / sub / f"{v}_spp{spp}.json"
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def sums(items, arm, roi, q):
    b = v = 0.
    for it in items:
        d = it["decomposition"].get(arm, {}).get(q, {}).get(roi)
        if d is None:
            continue
        b += d["sse_bias2"]
        v += d["sse_var"]
    return b, v


def paired(xs, ys):
    r = [math.log(x / y) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(r) < 2:
        return None
    m, s = float(np.mean(r)), float(np.std(r, ddof=1))
    h = T975 * s / math.sqrt(len(r))
    return {"gm": math.exp(m), "lo95": math.exp(m - h), "hi95": math.exp(m + h), "n": len(r)}


def main():
    an = json.loads((C.OUT / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    res = {"note": "descriptive post-analysis; not part of the frozen mapping"}
    for scene, sub, qkey, sfx in (("sss", "CAR1", "sss_qualification", ""), ("lr3", "lr3", "lr3_qualification", "_LR3")):
        views = an[qkey]["qualified"]
        items = load(sub, views)
        fam = {"U": "U", "G": "G" + sfx, "T": "T" + sfx, "D": "D" + sfx}
        dec = {}
        for roi in ROIS[scene]:
            for q in ("total", "low", "high"):
                per = {f: [sums(items, f"{a}_r{k}", roi, q) for k in range(REAL)] for f, a in fam.items()}
                if any(b + v == 0 for f in per for b, v in per[f]):
                    continue
                rec = {f"{f}|share_bias2": float(np.mean([b / (b + v) for b, v in per[f]])) for f in per}
                for a, b_ in (("T", "U"), ("G", "U"), ("D", "U"), ("T", "G"), ("T", "D")):
                    rec[f"{a}/{b_}|bias2"] = paired([x[0] for x in per[a]], [x[0] for x in per[b_]])
                    rec[f"{a}/{b_}|var"] = paired([x[1] for x in per[a]], [x[1] for x in per[b_]])
                dec[f"{roi}|{q}"] = rec
        beta = {}
        for f in ("G", "T", "D"):
            for roi in ("all", "transport_boundary", "cls_smooth"):
                vals = []
                for k in range(REAL):
                    xs = [it["beta"][f"{fam[f]}_r{k}"][roi] for it in items
                          if f"{fam[f]}_r{k}" in it.get("beta", {}) and roi in it["beta"][f"{fam[f]}_r{k}"]]
                    if xs:
                        vals.append(np.mean(np.asarray(xs), 0))
                if not vals:
                    continue
                b = np.mean(np.stack(vals), 0)
                nrel = b.size // (PASSES * len(COMPS))
                rel = ("edir",) + (("R1",) if f == "T" else ("R1D",) if f == "D" else ())
                beta[f"{f}|{roi}"] = {rel[r]: {f"pass{p + 1}_{c}": float(b[r * PASSES * 2 + p * 2 + ci])
                                               for p in range(PASSES) for ci, c in enumerate(COMPS)} for r in range(nrel)}
        res[scene] = {"views": views, "decomposition": dec, "beta": beta}
    C.write(C.OUT / "analysis" / "decomp.json", res)
    print("DECOMP_DONE", flush=True)


if __name__ == "__main__":
    main()
