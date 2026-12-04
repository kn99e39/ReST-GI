"""WL117 historical-runtime dumps for the native-transport qualification (run in the HISTORICAL environments; read by test_r117).

--scene sss (ECRO cu128 venv, Mitsuba 3.5.1 / Dr.Jit 0.4.6): CarState('CAR1').regenerate (the WL114-WL116 table path), frame9_dev
             (splitmix launches), desc_r116.Ctx116X.guide_pass_x (T: edir + R1) and guide_pass_u (U) for the cases below.
--scene lr3 (TransGI venv, Mitsuba 3.6.4): lr3_r115.LR3 with WL115's F_10202 table, frame9_dev, stageB_lr3_r116.guide_pass_x / guide_pass.
Every case is also rendered twice with the same seed (historical native repeatability).
-> OUT/native/hist_<scene>_<case>.npz
"""
import argparse
import os
import time

import numpy as np
import torch

import common_r117 as C

SSS_CASES = (("F0", "F0_V0"), ("F0", "F0_H1"), ("geo", "E_geo1"), ("lgt", "E_lgt1"))
LR3_CASES = ((640, 360, "LD00"), (640, 360, "LG01"), (1280, 720, "LD00"))


def save(name, d):
    (C.OUT / "native").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "native" / f"{name}.npz", **{k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in d.items()})


def flat(g, pre):
    out = {}
    for k, v in g.items():
        if isinstance(v, dict):
            for q, x in v.items():
                out[f"{pre}x_{q}"] = x
        else:
            out[f"{pre}{k}"] = v
    return out


def sss():
    import desc_r116 as D
    import rt_r115 as R
    import views_r116 as VW
    V = VW.load("sss")
    cs = R.CarState("CAR1")
    for i, (case, tag) in enumerate(SSS_CASES):
        v = V[tag]
        tb, _ = cs.regenerate(v["g"], v["l"])
        ctx = D.Ctx116X(v["g"])
        L = D.K.PT.Lights(v["l"])
        s = C.seed("test", 0, i, 0)
        f1 = ctx.frame9_dev(L, v["cam"], 4, s, tb["rep"])
        f2 = ctx.frame9_dev(L, v["cam"], 4, s, tb["rep"])
        gT = ctx.guide_pass_x(v["cam"], 4, ("edir", "R1"), rep=tb["rep"], lights=L)
        gU = ctx.guide_pass_u(v["cam"], 4, material=True, scf=True, fused=True)
        d = {"T": np.asarray(tb["rep"]["T"], np.float32), "Kp": np.asarray(tb["rep"]["Kp"]), "off": np.asarray(tb["rep"]["off"]),
             "frame": f1, "frame2": f2, "seed": np.array(s), "state": np.array(v["state"]), "cam": np.array(repr(v["cam"]))}
        d.update(flat(gT, "gT_"))
        d.update(flat(gU, "gU_"))
        save(f"hist_sss_{case}_{tag}", d)
        print("HIST", "sss", case, tag, flush=True)


def lr3():
    import lr3_r115 as A
    import stageB_lr3_r116 as BL
    import views_r116 as VW
    V = VW.load("lr3")
    lr = A.LR3(C.C6A.C6.C5.LR3_XML)
    with np.load(C.C6A.OUT115 / "lr3" / f"table_{C.C6A.C6.C5.LR3_PRIMARY}.npz") as z:
        Bt = np.ascontiguousarray(z["B"], np.float32)
    lr.set_table(Bt)
    tab = A.P.fl(Bt)
    for i, (W, H, tag) in enumerate(LR3_CASES):
        cam = V[tag]["cam"]
        res = (W, H)
        sens = A.sensor(cam, res)
        s = C.seed("test", 1, i, 0)
        f1 = lr.frame9_dev(cam, res, 4, s, sens=sens)
        f2 = lr.frame9_dev(cam, res, 4, s, sens=sens)
        gT = BL.guide_pass_x(lr, cam, res, 4, ("edir", "R1"), table=tab, sens=sens)
        gU = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
        import drjit as dr_
        rp = A.mi.PCG32(size=8, initstate=A.mi.UInt64(1234567), initseq=A.mi.UInt64(0))
        d = {"rng_probe": np.asarray(rp.next_float32()), "drjit_version": np.array(dr_.__version__), "B": Bt, "frame": f1, "frame2": f2, "seed": np.array(s), "cam": np.array(repr(cam))}
        d.update(flat(gT, "gT_"))
        d.update(flat(gU, "gU_"))
        save(f"hist_lr3_{W}x{H}_{tag}", d)
        print("HIST", "lr3", W, H, tag, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    t0 = time.time()
    sss() if a.scene == "sss" else lr3()
    print("HIST_DONE", a.scene, round(time.time() - t0, 1), flush=True)
