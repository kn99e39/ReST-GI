"""WL116A Stage C exact-acquisition equivalence (frozen criteria: protocol/rep116a.json 'stage_c').

For every listed view and arm (G = edir; T = edir + R1; D = edir + R1D), the WL116 acquisition pass (desc_r116.Ctx116X.guide_pass_x
/ stageB_lr3_r116.guide_pass_x, fields by recon_r116.field) and the exact-acquisition passes (acq_r116a.guide_pass_sss /
guide_pass_lr3 with impl 'dev' and 'fused') are run on the same camera / state / table; every guide and descriptor tensor is
compared bitwise (max absolute difference recorded otherwise).
  --scene sss --car CAR1   every dev and sealed116 view, the edit views E_geo1-4 / E_lgt1-3 and their bases (each state's
                           tables regenerated natively once, the deranged table by core113.corrupt_car with WL116's seed)
  --scene sss --car CAR2   sealed116 Y00-Y03
  --scene lr3              dev LD00-LD05 and final116 LG00-LG11 at 640 x 360, LD00 / LD01 at 512 x 512 and 1280 x 720
Also: (a) the native frame with the same seed before and after an acquisition pass (RNG / output independence; LR3 bitwise,
SSS within the Stage A repeatability |delta| <= 6e-8), (b) the first call of the fused field kernels in this process (Triton
compilation or cache load) against the steady state.
-> OUT/stageC/acq_equiv_<scene>[_<car>].json
"""
import argparse
import time

import numpy as np
import torch

import acq_r116a as AQ
import common_r116a as C


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cmp(ref, g):
    out = {"bitwise": True, "maxabs": {}}
    for k in ref:
        if isinstance(ref[k], dict):
            for q in ref[k]:
                e = bool(torch.equal(ref[k][q], g[k][q]))
                out["bitwise"] &= e
                if not e:
                    out["maxabs"][f"x.{q}"] = float((ref[k][q].float() - g[k][q].float()).abs().max())
        else:
            e = bool(torch.equal(ref[k], g[k]))
            out["bitwise"] &= e
            if not e:
                out["maxabs"][k] = float((ref[k].float() - g[k].float()).abs().max())
    return out


def field_timing(L, wR, wE, n=30):
    """device (CUDA events) and synchronized wall time of the descriptor statistics alone, per implementation, on the same lanes."""
    out = {}
    for impl in ("torch", "dev", "fused"):
        for x in ("edir", "R1"):
            fn = (lambda impl=impl, x=x: AQ._fields(L, (x,), wR, wE, impl))
            for _ in range(3):
                fn()
            dv, wl = [], []
            for _ in range(n):
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                e0.record()
                fn()
                e1.record()
                torch.cuda.synchronize()
                wl.append(1000 * (time.perf_counter() - t0))
                dv.append(e0.elapsed_time(e1))
            out[f"{x}_{impl}"] = {"device_ms": float(np.median(dv)), "wall_ms": float(np.median(wl))}
    return out


def first_call(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return {"first_ms": 1000 * (t1 - t0), "second_ms": 1000 * (t2 - t1)}


@torch.no_grad()
def sss(car):
    import core113 as K
    import desc_r116 as D
    import rt_r115 as R
    import views_r116 as VW
    V = VW.load("sss")
    if car == "CAR1":
        tags = [t for t, v in V.items() if v["cls"] in ("dev", "sealed116", "edited", "edit_base")]
    else:
        tags = ["Y00", "Y01", "Y02", "Y03"]
    tags.sort(key=lambda t: (V[t]["state"], V[t]["index"]))
    cs = R.CarState(car)
    res = {"scene": "sss", "car": car, "views": {}, "all_bitwise": True}
    cur = None
    for i, tag in enumerate(tags):
        v = V[tag]
        if v["state"] != cur:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = D.Ctx116X(v["g"])
            tbD = K.corrupt_car(tb, np.asarray(ctx.G.PSID), C.C6.CORRUPT_SEED)
            L = K.PT.Lights(v["l"])
            cur = v["state"]
        cam = v["cam"]
        rec = {}
        for arm, xn, rep in (("G", ("edir",), None), ("T", ("edir", "R1"), tb["rep"]), ("D", ("edir", "R1D"), tbD["rep"])):
            ref = ctx.guide_pass_x(cam, 4, xn, rep=rep, lights=L)
            for impl in ("dev", "fused"):
                if i == 0 and arm == "G" and impl == "fused":
                    res["first_call_fused_guides_G"] = first_call(lambda: AQ.guide_pass_sss(ctx, cam, 4, xn, rep, L, impl="fused"))
                g = AQ.guide_pass_sss(ctx, cam, 4, xn, rep, L, impl=impl)
                c = cmp(ref, g)
                rec[f"{arm}_{impl}"] = c
                res["all_bitwise"] &= c["bitwise"]
        res["views"][tag] = rec
        if not all(x["bitwise"] for x in rec.values()):
            log("NOT_BITWISE", tag, rec)
        if i == 0:                                   # native frame before / after an acquisition pass, same seed
            _, Ln = AQ.guide_pass_sss(ctx, cam, 4, ("edir", "R1"), tb["rep"], L, impl="fused", return_lanes=True)
            res["field_timing_512x512"] = field_timing(Ln, "rw", "ok")
            del Ln
            s = C.seed("devA", 0, 0, 0)
            f1 = ctx.frame9_dev(L, cam, 4, s, tb["rep"])
            AQ.guide_pass_sss(ctx, cam, 4, ("edir", "R1"), tb["rep"], L, impl="fused")
            f2 = ctx.frame9_dev(L, cam, 4, s, tb["rep"])
            res["frame_independence"] = {"bitwise": bool(torch.equal(f1, f2)), "maxabs": float((f1 - f2).abs().max()),
                                         "within_repeatability_6e-8": bool(float((f1 - f2).abs().max()) <= 6e-8)}
        K.dr.flush_malloc_cache()
    res["n_views"] = len(tags)
    log("ACQ_EQUIV", "sss", car, {k: res[k] for k in ("n_views", "all_bitwise")}, res.get("frame_independence"))
    return res


@torch.no_grad()
def lr3():
    import lr3_r115 as A
    import stageB_lr3_r116 as BL
    import views_r116 as VW
    V = VW.load("lr3")
    lr = A.LR3(C.C6.C5.LR3_XML)
    with np.load(C.OUT115 / "lr3" / f"table_{C.C6.C5.LR3_PRIMARY}.npz") as z:
        Bt = np.ascontiguousarray(z["B"], np.float32)
    lr.set_table(Bt)
    perm = C.C6.shape_permutation(np.asarray(lr.ctx.G.POBJ), C.C6.CORRUPT_SEED)
    tab, tabD = A.P.fl(Bt), A.P.fl(np.ascontiguousarray(Bt[perm]))
    jobs = [(t, (640, 360)) for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("dev", "final116")]
    jobs += [(t, r) for r in ((512, 512), (1280, 720)) for t in ("LD00", "LD01")]
    res = {"scene": "lr3", "views": {}, "all_bitwise": True}
    for i, (tag, r) in enumerate(jobs):
        cam = V[tag]["cam"]
        sens = A.sensor(cam, r)
        rec = {}
        for arm, xn, t_ in (("G", ("edir",), None), ("T", ("edir", "R1"), tab), ("D", ("edir", "R1D"), tabD)):
            ref = BL.guide_pass_x(lr, cam, r, 4, xn, table=t_, sens=sens)
            for impl in ("dev", "fused"):
                if i == 0 and arm == "G" and impl == "fused":
                    res["first_call_fused_guides_G"] = first_call(lambda: AQ.guide_pass_lr3(lr, cam, r, 4, xn, t_, sens, impl="fused"))
                g = AQ.guide_pass_lr3(lr, cam, r, 4, xn, t_, sens, impl=impl)
                c = cmp(ref, g)
                rec[f"{arm}_{impl}"] = c
                res["all_bitwise"] &= c["bitwise"]
        res["views"][f"{tag}_{r[0]}x{r[1]}"] = rec
        if not all(x["bitwise"] for x in rec.values()):
            log("NOT_BITWISE", tag, r, rec)
        if i == 0 or (tag == "LD00" and r == (1280, 720)):
            _, Ln = AQ.guide_pass_lr3(lr, cam, r, 4, ("edir", "R1"), tab, sens, impl="fused", return_lanes=True)
            res[f"field_timing_{r[0]}x{r[1]}"] = field_timing(Ln, "rw", "ew")
            del Ln
        if i == 0:
            s = C.seed("devA", 1, 0, 0)
            f1 = lr.frame9_dev(cam, r, 4, s, sens=sens)
            AQ.guide_pass_lr3(lr, cam, r, 4, ("edir", "R1"), tab, sens, impl="fused")
            f2 = lr.frame9_dev(cam, r, 4, s, sens=sens)
            res["frame_independence"] = {"bitwise": bool(torch.equal(f1, f2)), "maxabs": float((f1 - f2).abs().max())}
        A.dr.flush_malloc_cache()
    res["n_views"] = len(jobs)
    log("ACQ_EQUIV", "lr3", {k: res[k] for k in ("n_views", "all_bitwise")}, res.get("frame_independence"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--car", default="CAR1", choices=("CAR1", "CAR2"))
    a = ap.parse_args()
    (C.OUT / "stageC").mkdir(parents=True, exist_ok=True)
    out = sss(a.car) if a.scene == "sss" else lr3()
    C.write(C.OUT / "stageC" / (f"acq_equiv_{a.scene}" + (f"_{a.car}" if a.scene == "sss" else "") + ".json"), out)
    log("STAGEC_COMPLETE", a.scene)
