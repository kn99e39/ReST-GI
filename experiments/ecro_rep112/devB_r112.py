"""WL112 Stage B development evaluation (dev views Q00-Q07 without Q05, WL111A dev references; never the final views).
Cold frames, history-free, every arm on the identical current-frame observations of each seed (paired):

  R3 (frozen WL105), S111A r0 / r1 (frozen WL111A), and the matched dev arms <TAG>_<ARM> for the given tags.
  Descriptors: G1 from the same frame's samples (read-only frame tap), R1 / R1p from the guide-pass tap.

Per (view, spp, arm, component, ROI): bias^2 / variance / debiased MSE over n independent frames (common_r111a.decompose),
signed bias and silhouette gradient ratio of the mean.

python devB_r112.py LABEL N TAG [TAG ...]      -> OUT/stageB/<LABEL>.json
"""
import argparse
import time

import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import ladder_r112 as L
import r3_r111
import recon_r111 as RC
import recon_r111a as RA
import recon_r112 as RP
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C, A = K.C, K.A
W = C.RES
DEV_SPP = (1, 2, 4, 8)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def g1_of(comps, m2, spp):
    if spp < 2:
        return torch.zeros(2, W, W, device=comps.device)
    lum = lambda a: I.LUMA[0] * a[0] + I.LUMA[1] * a[1] + I.LUMA[2] * a[2]
    ml, mh = lum(comps[0:3] + comps[3:6]), lum(comps[6:9])
    var = torch.stack([m2[0] - ml * ml, m2[1] - mh * mh]).clamp(min=0) * (spp / (spp - 1))
    return var.sqrt()


def main(label, n, tags):
    out = K.OUT / "stageB"
    out.mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = eng0.state, eng0.revision
    perm = L.permutation(eng.rt)
    _, Bpd = L.permuted_table(eng, perm)
    Bq, Bqd = eng.bq_table()
    Bqpd = I.R.t2d(Bq.view(-1, I.NB, 3)[torch.as_tensor(perm, device=Bq.device)].contiguous().view(-1))
    r3 = r3_r111.load_r3()
    hist = {f"S111A_r{ri}": RA.load_candidate(A.OUT / "models" / f"S111A_r{ri}.pt", "fullres") for ri in (0, 1)}
    arms = {f"{t}_{a}": RP.load(K.OUT / "models" / f"{t}_{a}.pt", a) for t in tags for a in RP.ARMS
            if (K.OUT / "models" / f"{t}_{a}.pt").exists()}
    cams = SQ.wl105_cameras()
    res = {}
    for v in A.DEV_USED:
        vi = A.DEV_VIEWS.index(v)
        cam = E.cam_dict(cams[v])
        ref, var_ref, aux = SA.load_devref(v)
        masks = C.rois(aux)
        g4 = eng.readout(cam, 4)
        rd = {"r1": g4["R1"], "r1p": eng.readout(cam, 4, table=Bpd)["R1"], "rq": eng.readout(cam, 4, table=Bqd)["R1"],
              "rqp": eng.readout(cam, 4, table=Bqpd)["R1"]}
        g8 = eng.guides(cam, 8)
        for si, spp in enumerate(DEV_SPP):
            t0 = time.perf_counter()
            mom = {}
            ess = torch.full((W, W), float(spp), device="cuda")
            for k in range(n):
                comps, m2 = eng.frame_inst(cam, spp, K.seed("devset", vi, si, k))
                g1 = g1_of(comps, m2, spp)
                low, high = RC.raw_low_high(comps)
                outs = {"R0": (low, high)}
                with torch.no_grad():
                    _, parts = r3(comps[None], r3_r111.aux14(g8, spp))
                outs["R3"] = (parts["low"][0], parts["high"][0])
                for name, c in hist.items():
                    outs[name] = c.spatial(low, high, ess, g4)
                for name, c in arms.items():
                    outs[name] = c.spatial_desc(low, high, ess, g4, g1, rd)
                for arm, (lo, hi) in outs.items():
                    for comp, y in (("low", lo), ("high", hi), ("total", lo + hi)):
                        if (arm, comp) not in mom:
                            mom[(arm, comp)] = A.Moments((3, W, W), torch)
                        mom[(arm, comp)].add(y)
            cell = {}
            for (arm, comp), mo in mom.items():
                m, s2 = mo.mean_var()
                d = cell.setdefault(arm, {}).setdefault(comp, {})
                for roi, mk in masks.items():
                    if not mk.any():
                        continue
                    d[roi] = A.decompose(m, s2, n, ref[comp], var_ref[comp], mk)
                    if comp == "total":
                        d[roi]["signed_bias_of_mean"] = C.signed_bias(m, ref["total"], mk)
                        if roi in ("silhouette", "material_boundary"):
                            d[roi]["grad_ratio_of_mean"] = C.grad_ratio(m, ref["total"], mk)
            res.setdefault(v, {})[str(spp)] = cell
            C.write(out / f"{label}.partial.json", {"n": n, "cells": res})
            log(label, v, spp, round(time.perf_counter() - t0, 1), "s",
                {a: round(cell[a]["total"]["primary"]["rel_rmse"] or 0, 4) for a in cell})
    C.write(out / f"{label}.json", {"n": n, "tags": tags, "views": list(A.DEV_USED), "spp": list(DEV_SPP), "cells": res,
                                    "admission": audit})
    print("DEVB_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("n", type=int)
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    main(a.label, a.n, a.tags)
