"""WL111A owner-requested addition: T_PHYSICAL (descriptive) for H1 / H2 against the corrected WL110 REF_FULL (wl110fix).

The final quality run compared H1 / H2 with WL110's S0_H1 / S0_H2 REF_FULL, which are V0-camera renders (camera-cache
defect), so those T_PHYSICAL numbers are invalid. This replays exactly the final quality items of H1 / H2 (same seeds,
same eager executions; nothing re-selected) and scores them against the corrected references. The replay must reproduce
the stored T_ECRO TOTAL metrics exactly (determinism check); the stored evidence is not modified.

python physfix_r111a.py     -> OUT/final/physical_corrected/<view>_spp<k>.json, <view>_phys.npz, summary.json
"""
import math
import time

import numpy as np

import common_r111a as A
import common_r111 as C
import engine_r111 as E
import evalF_r111a as EF
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch


def phys(v):
    d = A.OUT / "wl110fix" / "refs"
    hs = []
    for h in (0, 1):
        with np.load(d / f"S0_{v}_FULL_h{h}.npz") as z:
            hs.append((z["e1"] + z["e2"] + z["h"]).astype(np.float64).transpose(2, 0, 1))
    return (hs[0] + hs[1]) / 2, (hs[0] - hs[1]) ** 2 / 4, {f"h{h}": C.sha(d / f"S0_{v}_FULL_h{h}.npz") for h in (0, 1)}


def main():
    out = A.OUT / "final" / "physical_corrected"
    out.mkdir(parents=True, exist_ok=True)
    eng, audit = SA.setup()
    arms = EF.Arms()
    st = EF.states()
    row0 = SQ.rows()[0]
    eng.set_state(row0["geom"], row0["lights"][0])
    hist = SQ.wl105_cameras()
    grid = EF.P["quality_protocol"]["spp_grid"]
    summ = {"source": "results/ecro_recon111a/wl110fix (corrected WL110 S0 REF_FULL, LabServer70)", "views": {}}
    for v in ("H1", "H2"):
        cam = E.cam_dict(hist[v])
        ref, var, aux, _ = EF.load_ref(v, st)
        masks = C.rois(aux)
        pm, pv, psha = phys(v)
        np.savez_compressed(out / f"{v}_phys.npz", phys=pm.astype(np.float16))
        g4, g8 = eng.guides(cam, 4), eng.guides(cam, 8)
        vi = EF.P["views"]["historical"].index(v)
        s = {"sha256": psha, "ref_precision": EF.ref_precision(pm, pv, masks),
             "phys_minus_ecro": {k: math.sqrt(max(float(((pm - ref["total"])[:, m] ** 2).mean()) - float(pv[:, m].mean())
                                                  - float(var["total"][:, m].mean()), 0.0) / float((ref["total"][:, m] ** 2).mean()))
                                 for k, m in masks.items() if m.any()},
             "phys_minus_ecro_signed": {k: C.signed_bias(pm, ref["total"], m) for k, m in masks.items() if m.any()},
             "replay_max_abs_diff": 0.0, "spp": {}}
        for si, spp in enumerate(grid):
            stored = C.read(A.OUT / "final" / "quality" / f"{v}_spp{spp:02d}.json")
            rec = {"reps": []}
            for rep in range(EF.P["quality_protocol"]["replicates"]):
                sd = A.seed("eval_static", 0, vi * 10 + si, rep)
                assert sd == stored["reps"][rep]["seed"]
                comp = eng.frame(cam, spp, sd)
                outs = arms.eager(comp, spp, g4, g8)
                r = {}
                for arm, (lo, hi) in outs.items():
                    y = EF.np3(lo + hi)
                    tm = C.frame_metrics(y, ref["total"], var["total"], masks)
                    s["replay_max_abs_diff"] = max(s["replay_max_abs_diff"], max(
                        abs(tm[k]["mse"] - stored["reps"][rep][arm]["total"][k]["mse"]) for k in tm))
                    r[arm] = C.frame_metrics(y, pm, pv, masks)
                rec["reps"].append(r)
            C.write(out / f"{v}_spp{spp:02d}.json", rec)
            s["spp"][str(spp)] = {arm: {roi: float(np.mean([x[arm][roi]["rel_rmse"] for x in rec["reps"]])) for roi in
                                        ("primary", "sss_interior", "silhouette", "material_boundary", "contact")}
                                  for arm in rec["reps"][0]}
            print(time.strftime("%H:%M:%S"), v, spp, {a: round(x["primary"], 4) for a, x in s["spp"][str(spp)].items()}, flush=True)
        summ["views"][v] = s
    summ["replay_exact"] = all(x["replay_max_abs_diff"] == 0.0 for x in summ["views"].values())
    C.write(out / "summary.json", summ)
    print("PHYSFIX_COMPLETE", summ["replay_exact"], {v: x["phys_minus_ecro"]["primary"] for v, x in summ["views"].items()}, flush=True)


if __name__ == "__main__":
    main()
