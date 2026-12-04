"""WL116A reviewer images (descriptive): original vs exact-execution / exact-acquisition reconstructions on a sealed decision view
(WL116 eval seed, replicate 0, 4 spp, T_r0), and the Stage D development error maps of the probed information reductions
(development views only).

python vis_r116a.py --scene sss|lr3      -> OUT/vis/vis_<scene>.npz
"""
import argparse

import numpy as np
import torch

import acq_r116a as AQ
import common_r116a as C
import probeD_r116a as PD
import recon_r116 as R6
import recon_r116a as RX


@torch.no_grad()
def main(scene):
    import eval_r116 as EV
    S = EV.SSS("CAR1") if scene == "sss" else EV.LR3S()
    sfx = "" if scene == "sss" else "_LR3"
    net = R6.load_t(C.MODELS116 / f"T{sfx}_r0.pt")
    out = {}
    tag = "Y00" if scene == "sss" else "LG01"
    v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(tag)
    xf = EV.xfields(dsc)
    xd = R6.stack_fields([xf["edir"], xf["R1"]])
    s = EV.eval_seed(scene, v["index"], 4, 0, "CAR1")
    comps = S.frame(cam, 4, s)
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    a = R6.run_t(net, low, high, 4, g4, xd, fused=True)
    b = RX.run_x(net, low, high, 4, g4, xd)
    if scene == "sss":
        ge = AQ.guide_pass_sss(S.ctx, cam, 4, ("edir", "R1"), S.tb["rep"], S.L, impl="fused")
    else:
        ge = AQ.guide_pass_lr3(S.lr3, cam, S.res, 4, ("edir", "R1"), S.tabs["R1"], S.sens, impl="fused")
    c = RX.run_x(net, low, high, 4, ge, ge["x"])
    out[f"{tag}_ref"] = ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]
    out[f"{tag}_input"] = (low + high).cpu().numpy()
    out[f"{tag}_T_orig"] = (a[0] + a[1]).cpu().numpy()
    out[f"{tag}_T_exec"] = (b[0] + b[1]).cpu().numpy()
    out[f"{tag}_T_exact"] = (c[0] + c[1]).cpu().numpy()
    # Stage D development error maps
    dtag = "F1_W0" if scene == "sss" else "LD00"
    v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(dtag)
    if scene == "sss":
        gT, L = AQ.guide_pass_sss(S.ctx, cam, 4, ("edir", "R1"), S.tb["rep"], S.L, impl="fused", return_lanes=True)
        wR, wE = "rw", "ok"
    else:
        gT, L = AQ.guide_pass_lr3(S.lr3, cam, S.res, 4, ("edir", "R1"), S.tabs["R1"], S.sens, impl="fused", return_lanes=True)
        wR, wE = "rw", "ew"
    s = C.seed("devA", (0 if scene == "sss" else 1), 0, 0)
    comps = S.frame(cam, 4, s)
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    out[f"{dtag}_ref"] = ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]
    e = RX.run_x(net, low, high, 4, g4, gT["x"])
    out[f"{dtag}_T_exact"] = (e[0] + e[1]).cpu().numpy()
    s4 = PD.sub4_fields(L, ("edir", "R1"), wR, wE)
    r4 = RX.run_x(net, low, high, 4, g4, s4)
    out[f"{dtag}_T_sub4"] = (r4[0] + r4[1]).cpu().numpy()
    out[f"{dtag}_mu_edir_exact"] = gT["x"]["mu"][0].cpu().numpy()
    out[f"{dtag}_mu_edir_sub4"] = s4["mu"][0].cpu().numpy()
    if scene == "lr3":
        Le = PD.klight1_edir_lr3(S.lr3, cam, S.res, S.sens)
        fk = R6.stack_fields([AQ.field_fused(Le["e0"], Le["e1"], Le["e2"], Le["ew"], C.LUMA),
                              AQ.field_fused(L["r0"], L["r1"], L["r2"], L["rw"], C.LUMA)])
        rk = RX.run_x(net, low, high, 4, g4, fk)
        out[f"{dtag}_T_klight1"] = (rk[0] + rk[1]).cpu().numpy()
        out[f"{dtag}_mu_edir_klight1"] = fk["mu"][0].cpu().numpy()
    (C.OUT / "vis").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "vis" / f"vis_{scene}.npz", **out)
    print("VIS_DONE", scene, {k: float(np.abs(out[f"{tag}_T_orig"] - out[f"{tag}_T_{q}"]).max()) for k, q in (("exec", "exec"), ("exact", "exact"))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    main(ap.parse_args().scene)
