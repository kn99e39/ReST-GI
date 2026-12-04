"""WL117 reviewer images (descriptive, after the final evidence): RAW / U / G / T / D through the integrated pipeline (graphs, realization
r0) on decision views of the current runtime, the T_ECRO_current reference, per-pixel error and signed bias maps.

Views: SSS Y00 (sealed116), SSS E_geo1 (edited geometry), LR3 LG01 (final116). Observations: WL117 'eval' seeds of eval_r117 --mode
fresh (replicates 0-7 at 4 spp; replicate 0 shown); bias map = mean over the 8 replicates minus the reference (TOTAL).
python vis_r117.py --scene sss|lr3      -> OUT/vis/vis_<scene>.npz
"""
import argparse

import numpy as np

import common_r117 as C

MODES = ("RAW", "U", "G", "T", "D")


def main(scene):
    import torch
    import eval_r117 as EV
    import pipe_r117 as PP
    import json
    an = json.loads((C.OUT / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    S = EV.SSSCur("hist" if an.get("sss_reference_reuse") else "current") if scene == "sss" else EV.LR3Cur("current")
    pl = PP.Pipeline(S.rt, scene)
    out = {}
    for tag in (("Y00", "E_geo1") if scene == "sss" else ("LG01",)):
        v, cam, ref_mean, ref_var, meta, aux, gs, dsc, hist, cls = S.prepare(tag)
        ref = ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]
        acc = {m: None for m in MODES}
        for r in range(8):
            s = EV.fresh_seed(scene, v["index"], 4, r)
            comps = S.frame(cam, 4, s).clone()
            for m in MODES:
                lo, hi = pl.reconstruct(comps, 4, cam, m, 0)
                y = (lo + hi).double().cpu().numpy()
                acc[m] = y if acc[m] is None else acc[m] + y
                if r == 0:
                    out[f"{tag}_{m}"] = y.astype(np.float32)
        for m in MODES:
            mean = acc[m] / 8
            out[f"{tag}_{m}_bias"] = (mean - ref).astype(np.float32)
        out[f"{tag}_ref"] = ref.astype(np.float32)
        out[f"{tag}_valid"] = aux["valid_frac"].astype(np.float32)
        torch.cuda.empty_cache()
    pl.release()
    (C.OUT / "vis").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "vis" / f"vis_{scene}.npz", **out)
    print("VIS117", scene, sorted(out), flush=True)


if __name__ == "__main__":
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    main(a.scene)
    os._exit(0)
