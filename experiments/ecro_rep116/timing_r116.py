"""WL116 online cost of the TCK mechanism on the Main RTX 5080 (one process; exclusivity checked before / after; WL115 timing
statements). Realizations of an arm have identical cost; T and D have identical cost (same acquisition, another table).

--scene sss (ECRO-CAR env; 512 x 512, F0, cameras F0_V0 / F0_H1):
  components  medians over interleaved rounds: guide pass U (keys + SCF-9 + material; rt_r115), guide pass + R1 (desc_r116.
              Ctx116X.guide_pass_x 'R1'), guide pass + edir ('edir'), reconstruction U (GraphU) and TCK (GraphT), native frame at
              1 / 4 / 8 spp (frame9_dev), and the camera-changing subsystem (guide pass + reconstruction) per arm U / T / G
  static      camera / state fixed, guides cached: frame + reconstruction (U, T)
  moving      camera alternates every frame: guides + frame + reconstruction (U, T, G)
  equality    fused online pass vs guide_pass_u + desc_pass (guides bitwise, descriptor field bitwise); GraphT vs run_t
--scene lr3 (TransGI env; 640 x 360, 512 x 512, 1280 x 720; camera LD00 / LD01): the same components and equality.
-> OUT/timing/timing_<scene>.json

python timing_r116.py --scene sss|lr3 [--smoke]
"""
import argparse
import random
import time

import numpy as np
import torch

import common_r116 as C
import recon_r115 as RU
import recon_r116 as R6
import timing_r114 as T4

log = T4.log


def interleaved(fns, rounds, warm, rng):
    """fns: {name: callable returning seconds or None (timed internally)} -> {name: [ms]}"""
    for _ in range(warm):
        for f in fns.values():
            f()
    out = {k: [] for k in fns}
    for _ in range(rounds):
        order = list(fns)
        rng.shuffle(order)
        for k in order:
            out[k].append(1000.0 * fns[k]())
    return out


def timed(fn):
    def run():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t0
    return run


def summarize(ts):
    return {k: {"median_ms": float(np.median(v)), "p10_ms": float(np.percentile(v, 10)), "p90_ms": float(np.percentile(v, 90))} for k, v in ts.items()}


def sss(smoke):
    import core113 as K
    import desc_r116 as D
    import rt_r115 as R
    V = {v["key"]: v for v in K.views().values()}
    v0 = V["F0"]
    cams = (dict(K.views()["F0_V0"]["cam"]), dict(K.views()["F0_H1"]["cam"]))
    cs = R.CarState("CAR1")
    tb, _ = cs.regenerate(v0["g"], v0["l"])
    ctx = D.Ctx116X(v0["g"])
    L = K.PT.Lights(v0["l"])
    unet = RU.load_am(C.MODELS115 / "U_r0.pt")
    tnet, gnet = R6.TNet(2).cuda().eval(), R6.TNet(1).cuda().eval()
    gu, gt, gg = RU.GraphU(unet), R6.GraphT(tnet), R6.GraphT(gnet)
    rounds, warm = (3, 1) if smoke else (30, 5)
    rng = random.Random(C.seed("timing", 0, 0, 0))
    res = {"excl_before": T4.exclusive()}
    # equality of the online pass with the separate passes
    g_u = ctx.guide_pass_u(cams[0], 4, material=True, scf=True, fused=True)
    g_t = ctx.guide_pass_x(cams[0], 4, ("edir", "R1"), rep=tb["rep"], lights=L)
    g_g = ctx.guide_pass_x(cams[0], 4, ("edir",), lights=L)
    dsc = ctx.desc_pass(cams[0], 4, {"R1": tb["rep"]}, L, addr_rep=tb["rep"])
    fR = R6.field(torch.stack([dsc[f"R1{c}"] for c in range(3)], 1), dsc["front"], C.LUMA)
    fE = R6.field(torch.stack([dsc[f"edir{c}"] for c in range(3)], 1), dsc["ok"], C.LUMA)
    sT, sG = R6.stack_fields([fE, fR]), R6.stack_fields([fE])
    eq = {"guides_bitwise": all(bool(torch.equal(g_u[k], g_t[k])) for k in ("keys", "scf", "normal", "depth", "valid_frac", "alb", "alb_std")),
          "field_T_bitwise": all(bool(torch.equal(sT[k], g_t["x"][k])) for k in sT),
          "field_G_bitwise": all(bool(torch.equal(sG[k], g_g["x"][k])) for k in sG)}
    comps = ctx.frame9_dev(L, cams[0], 4, C.seed("timing", 0, 1, 0), tb["rep"])
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    lo_g, hi_g = gt.run(low, high, 4, g_t, g_t["x"])
    lo_e, hi_e = R6.run_t(tnet, low, high, 4, g_t, g_t["x"], fused=True)
    eq["graph_t_vs_eager_rel"] = float(((lo_g + hi_g) - (lo_e + hi_e)).abs().sum() / (lo_e + hi_e).abs().sum())
    res["equality"] = eq
    log("EQUALITY", eq)
    st = {"cam": 0}

    def cam():
        return cams[st["cam"]]
    fns = {
        "guides_U": timed(lambda: ctx.guide_pass_u(cam(), 4, material=True, scf=True, fused=True)),
        "guides_T": timed(lambda: ctx.guide_pass_x(cam(), 4, ("edir", "R1"), rep=tb["rep"], lights=L)),
        "guides_G": timed(lambda: ctx.guide_pass_x(cam(), 4, ("edir",), lights=L)),
        "recon_U": timed(lambda: gu.run(low, high, 4, g_u)),
        "recon_T": timed(lambda: gt.run(low, high, 4, g_t, g_t["x"])),
        "recon_G": timed(lambda: gg.run(low, high, 4, g_g, g_g["x"])),
        "frame1": timed(lambda: ctx.frame9_dev(L, cam(), 1, C.seed("timing", 0, 2, 0), tb["rep"])),
        "frame4": timed(lambda: ctx.frame9_dev(L, cam(), 4, C.seed("timing", 0, 2, 1), tb["rep"])),
        "frame8": timed(lambda: ctx.frame9_dev(L, cam(), 8, C.seed("timing", 0, 2, 2), tb["rep"])),
        "sub_U": timed(lambda: gu.run(low, high, 4, ctx.guide_pass_u(cam(), 4, material=True, scf=True, fused=True))),
        "sub_T": timed(lambda: (lambda g: gt.run(low, high, 4, g, g["x"]))(ctx.guide_pass_x(cam(), 4, ("edir", "R1"), rep=tb["rep"], lights=L))),
        "sub_G": timed(lambda: (lambda g: gg.run(low, high, 4, g, g["x"]))(ctx.guide_pass_x(cam(), 4, ("edir",), lights=L))),
    }

    def flip():
        st["cam"] = 1 - st["cam"]
    ts = interleaved({k: (lambda f=f: (flip(), f())[1]) for k, f in fns.items()}, rounds, warm, rng)
    res["components"] = summarize(ts)
    res["components_raw_ms"] = ts
    c = res["components"]
    res["ratios"] = {"sub_T_over_U": c["sub_T"]["median_ms"] / c["sub_U"]["median_ms"],
                     "sub_G_over_U": c["sub_G"]["median_ms"] / c["sub_U"]["median_ms"],
                     "recon_T_over_U": c["recon_T"]["median_ms"] / c["recon_U"]["median_ms"],
                     "recon_G_over_U": c["recon_G"]["median_ms"] / c["recon_U"]["median_ms"],
                     "static_e2e4_T_over_U": (c["frame4"]["median_ms"] + c["recon_T"]["median_ms"]) / (c["frame4"]["median_ms"] + c["recon_U"]["median_ms"]),
                     "moving_e2e4_T_over_U": (c["frame4"]["median_ms"] + c["sub_T"]["median_ms"]) / (c["frame4"]["median_ms"] + c["sub_U"]["median_ms"]),
                     "moving_e2e4_G_over_U": (c["frame4"]["median_ms"] + c["sub_G"]["median_ms"]) / (c["frame4"]["median_ms"] + c["sub_U"]["median_ms"])}
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["excl_after"] = T4.exclusive()
    res["clean"] = bool(res["excl_before"]["ok"] and res["excl_after"]["ok"])
    log("RATIOS", {k: round(v, 3) for k, v in res["ratios"].items()})
    return res


def lr3(smoke):
    import lr3_r115 as A
    import stageB_lr3_r116 as BL
    import views_r115 as VW
    V = VW.load("lr3")
    lr = A.LR3(C.C5.LR3_XML)
    with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
        Bt = np.ascontiguousarray(z["B"], np.float32)
    lr.set_table(Bt)
    tab = A.P.fl(Bt)
    unet = RU.load_am(C.MODELS115 / "U_LR3_r0.pt")
    tnet, gnet = R6.TNet(2).cuda().eval(), R6.TNet(1).cuda().eval()
    rounds, warm = (3, 1) if smoke else (30, 5)
    rng = random.Random(C.seed("timing", 1, 0, 0))
    res = {"excl_before": T4.exclusive()}
    for res_ in ((640, 360), (512, 512), (1280, 720)):
        W, H = res_
        cams = (V["LD00"]["cam"], V["LD01"]["cam"])
        sens = [A.sensor(c, res_) for c in cams]
        gu, gt, gg = RU.GraphU(unet, H=H, W=W), R6.GraphT(tnet, H=H, W=W), R6.GraphT(gnet, H=H, W=W)
        rec = {}
        g_u = lr.guide_pass(cams[0], res_, 4, material=True, scf=True, sens=sens[0])
        g_t = BL.guide_pass_x(lr, cams[0], res_, 4, ("edir", "R1"), table=tab, sens=sens[0])
        g_g = BL.guide_pass_x(lr, cams[0], res_, 4, ("edir",), sens=sens[0])
        dsc = BL.desc_pass_lr3(lr, cams[0], res_, 4, {"R1": tab}, sens[0])
        fR = R6.field(torch.stack([dsc[f"R1{c}"] for c in range(3)], 1), dsc["front"], C.LUMA)
        fE = R6.field(torch.stack([dsc[f"edir{c}"] for c in range(3)], 1), dsc["ok"], C.LUMA)
        sT, sG = R6.stack_fields([fE, fR]), R6.stack_fields([fE])
        rec["equality"] = {"guides_bitwise": all(bool(torch.equal(g_u[k], g_t[k])) for k in ("keys", "scf", "normal", "depth", "valid_frac", "alb", "alb_std")),
                           "field_T_bitwise": all(bool(torch.equal(sT[k], g_t["x"][k])) for k in sT),
                           "field_G_bitwise": all(bool(torch.equal(sG[k], g_g["x"][k])) for k in sG)}
        comps = lr.frame9_dev(cams[0], res_, 4, C.seed("timing", 1, 1, 0), sens=sens[0])
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        st = {"cam": 0}

        def flip():
            st["cam"] = 1 - st["cam"]
        fns = {
            "guides_U": timed(lambda: lr.guide_pass(cams[st["cam"]], res_, 4, material=True, scf=True, sens=sens[st["cam"]])),
            "guides_T": timed(lambda: BL.guide_pass_x(lr, cams[st["cam"]], res_, 4, ("edir", "R1"), table=tab, sens=sens[st["cam"]])),
            "guides_G": timed(lambda: BL.guide_pass_x(lr, cams[st["cam"]], res_, 4, ("edir",), sens=sens[st["cam"]])),
            "recon_U": timed(lambda: gu.run(low, high, 4, g_u)),
            "recon_T": timed(lambda: gt.run(low, high, 4, g_t, g_t["x"])),
            "recon_G": timed(lambda: gg.run(low, high, 4, g_g, g_g["x"])),
            "frame1": timed(lambda: lr.frame9_dev(cams[st["cam"]], res_, 1, C.seed("timing", 1, 2, 0), sens=sens[st["cam"]])),
            "frame4": timed(lambda: lr.frame9_dev(cams[st["cam"]], res_, 4, C.seed("timing", 1, 2, 1), sens=sens[st["cam"]])),
            "frame8": timed(lambda: lr.frame9_dev(cams[st["cam"]], res_, 8, C.seed("timing", 1, 2, 2), sens=sens[st["cam"]])),
            "sub_U": timed(lambda: gu.run(low, high, 4, lr.guide_pass(cams[st["cam"]], res_, 4, material=True, scf=True, sens=sens[st["cam"]]))),
            "sub_T": timed(lambda: (lambda g: gt.run(low, high, 4, g, g["x"]))(BL.guide_pass_x(lr, cams[st["cam"]], res_, 4, ("edir", "R1"), table=tab, sens=sens[st["cam"]]))),
            "sub_G": timed(lambda: (lambda g: gg.run(low, high, 4, g, g["x"]))(BL.guide_pass_x(lr, cams[st["cam"]], res_, 4, ("edir",), sens=sens[st["cam"]]))),
        }
        ts = interleaved({k: (lambda f=f: (flip(), f())[1]) for k, f in fns.items()}, rounds, warm, rng)
        c = summarize(ts)
        rec["components"] = c
        rec["ratios"] = {"sub_T_over_U": c["sub_T"]["median_ms"] / c["sub_U"]["median_ms"],
                         "sub_G_over_U": c["sub_G"]["median_ms"] / c["sub_U"]["median_ms"],
                         "recon_T_over_U": c["recon_T"]["median_ms"] / c["recon_U"]["median_ms"],
                         "static_e2e4_T_over_U": (c["frame4"]["median_ms"] + c["recon_T"]["median_ms"]) / (c["frame4"]["median_ms"] + c["recon_U"]["median_ms"]),
                         "moving_e2e4_T_over_U": (c["frame4"]["median_ms"] + c["sub_T"]["median_ms"]) / (c["frame4"]["median_ms"] + c["sub_U"]["median_ms"])}
        res[f"{W}x{H}"] = rec
        log(f"{W}x{H}", rec["equality"], {k: round(v, 3) for k, v in rec["ratios"].items()})
        del gu, gt, gg
        torch.cuda.empty_cache()
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["excl_after"] = T4.exclusive()
    res["clean"] = bool(res["excl_before"]["ok"] and res["excl_after"]["ok"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = sss(a.smoke) if a.scene == "sss" else lr3(a.smoke)
    (C.OUT / "timing").mkdir(parents=True, exist_ok=True)
    C.write(C.OUT / "timing" / (f"timing_{a.scene}" + ("_smoke" if a.smoke else "") + ".json"), out)
    log("TIMING_COMPLETE", a.scene)
