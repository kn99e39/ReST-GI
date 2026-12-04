"""WL116A final online cost (frozen definitions: protocol/rep116a.json 'cost'): every implementation generation on the Main RTX 5080,
one exclusive process per scene, interleaved shuffled rounds (camera alternates every call), synchronized wall-clock medians.

Generations (G and T; D = T's cost: same statements, another table / weights):
  orig   WL116: historical acquisition (Ctx116X.guide_pass_x / stageB_lr3_r116.guide_pass_x) + GraphT
  exec   historical acquisition + GraphX (exact-execution operator)
  exact  exact acquisition (acq_r116a, fields 'fused') + GraphX
  U      WL115 guide pass + GraphU (the matched control, measured in every group)
Groups (at most two TCK graph pools resident: VRAM budget at 1280 x 720):
  T-group  U, T_orig, T_exec, T_exact: guides_*, recon_*, sub_* (camera-changing subsystem), native frames 1 / 2 / 4 / 6 / 8 spp
  G-group  U, G_orig, G_exec, G_exact
  edit     (SSS only) geometry edit SEQ_E_fresh_0 <-> SEQ_E_fresh_2 (E_geo1 camera) and light edit F0 <-> F0_L1 (F0_V0 camera):
           native transport regeneration + native frame (4 spp) + guide pass + reconstruction, for U, T_orig, T_exact; the state
           alternates every call (every call is a first use after invalidation)
Per group: device time of every CUDA-graph replay (event span), Dr.Jit kernel time of every guide pass (kernel history, separate
rounds), VRAM (torch reserved, nvidia-smi), graph-pool sizes. Ratios with a bootstrap 95 % interval of the median ratio
(rounds resampled, 2000 draws, seeded).
-> OUT/timing/timing_<scene>.json

python timing_r116a.py --scene sss|lr3 [--res WxH ...] [--rounds 30] [--warm 5]
"""
import argparse
import random
import time

import numpy as np
import torch

import acq_r116a as AQ
import common_r116a as C
import prof_r116a as PA
import recon_r115 as RU
import recon_r116 as R6
import recon_r116a as RX
import timing_r114 as T4

log = T4.log
SPPS = (1, 2, 4, 6, 8)


def boot_ratio(a, b, rng, n=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        j = rng.integers(0, len(b), len(b))
        r.append(np.median(a[i]) / np.median(b[j]))
    return {"ratio": float(np.median(a) / np.median(b)), "lo95": float(np.percentile(r, 2.5)), "hi95": float(np.percentile(r, 97.5))}


def graph_pool_mb(make):
    torch.cuda.synchronize()
    r0 = torch.cuda.memory_reserved()
    g = make()
    torch.cuda.synchronize()
    return g, (torch.cuda.memory_reserved() - r0) / 2 ** 20


class Gen:
    """acquisition functions per generation on a prof_r116a scene object S."""

    def __init__(self, S):
        self.S = S

    def guides(self, gen, arm, c):
        S = self.S
        if arm == "U" or gen in ("orig", "exec"):
            return S.guides(arm, c)
        xn = {"G": ("edir",), "T": ("edir", "R1")}[arm]
        if S.name == "sss":
            return AQ.guide_pass_sss(S.ctx, S.cams[c], 4, xn, S.tb["rep"], S.L, impl="fused")
        return AQ.guide_pass_lr3(S.lr, S.cams_[c], S.res, 4, xn, S.tab, S.sens[c], impl="fused")


def group(S, Gn, N, arm, res, rounds, warm, sidx, low, high, G0, with_frames):
    W, H = res
    st = {"c": 0}

    def flip():
        st["c"] = 1 - st["c"]
    rec = {"pools_mb": {}}
    gU, rec["pools_mb"]["U"] = graph_pool_mb(lambda: RU.GraphU(N["U"], H=H, W=W))
    gO, rec["pools_mb"][f"{arm}_orig"] = graph_pool_mb(lambda: R6.GraphT(N[arm], H=H, W=W))
    gX, rec["pools_mb"][f"{arm}_exec"] = graph_pool_mb(lambda: RX.GraphX(N[arm], H=H, W=W))
    o1 = [t.clone() for t in gO.run(low, high, 4, G0[arm], G0[arm]["x"])]
    o2 = [t.clone() for t in gX.run(low, high, 4, G0[arm], G0[arm]["x"])]
    rec["graph_exec_vs_orig_bitwise"] = bool(torch.equal(o1[0], o2[0]) and torch.equal(o1[1], o2[1]))
    ge = Gn.guides("exact", arm, 0)
    rec["guides_exact_vs_orig_bitwise"] = PA.same(G0[arm], ge)
    recon = {"U": lambda: gU.run(low, high, 4, G0["U"]),
             "orig": lambda: gO.run(low, high, 4, G0[arm], G0[arm]["x"]),
             "exec": lambda: gX.run(low, high, 4, G0[arm], G0[arm]["x"])}
    recon["exact"] = recon["exec"]
    fns = {"guides_U": PA.timed(lambda: Gn.guides("orig", "U", st["c"])),
           f"guides_{arm}_orig": PA.timed(lambda: Gn.guides("orig", arm, st["c"])),
           f"guides_{arm}_exact": PA.timed(lambda: Gn.guides("exact", arm, st["c"])),
           "recon_U": PA.timed(recon["U"]), f"recon_{arm}_orig": PA.timed(recon["orig"]), f"recon_{arm}_exec": PA.timed(recon["exec"]),
           "sub_U": PA.timed(lambda: gU.run(low, high, 4, Gn.guides("orig", "U", st["c"])))}
    for gen, gr in (("orig", gO), ("exec", gX), ("exact", gX)):
        fns[f"sub_{arm}_{gen}"] = PA.timed(lambda gen=gen, gr=gr: (lambda g: gr.run(low, high, 4, g, g["x"]))(Gn.guides(gen, arm, st["c"])))
    if with_frames:
        for spp in SPPS:
            fns[f"frame{spp}"] = PA.timed(lambda spp=spp: S.frame(st["c"], spp, C.seed("timing", sidx, 3, spp)))
    rng = random.Random(C.seed("timing", sidx, (W % 40) + (0 if arm == "T" else 40), H % 1000))
    ts = PA.interleaved(fns, rounds, warm, rng, flip)
    rec["wall"] = {k: PA.summ(v) for k, v in ts.items()}
    rec["wall_raw_ms"] = ts
    br = np.random.default_rng(C.seed("timing", sidx, 90, 0))
    rec["ratios"] = {f"sub_{arm}_{gen}_over_U": boot_ratio(ts[f"sub_{arm}_{gen}"], ts["sub_U"], br) for gen in ("orig", "exec", "exact")}
    rec["ratios"].update({f"recon_{arm}_{gen}_over_U": boot_ratio(ts[f"recon_{arm}_{gen}"], ts["recon_U"], br) for gen in ("orig", "exec")})
    rec["ratios"][f"added_acq_{arm}_exact_over_orig"] = {
        "ratio": (rec["wall"][f"guides_{arm}_exact"]["median"] - rec["wall"]["guides_U"]["median"])
        / (rec["wall"][f"guides_{arm}_orig"]["median"] - rec["wall"]["guides_U"]["median"])}
    rec["graph_device"] = {k: PA.graph_device_ms(f, 20) for k, f in (("recon_U", recon["U"]), (f"recon_{arm}_orig", recon["orig"]),
                                                                       (f"recon_{arm}_exec", recon["exec"]))}
    dk = {}
    for name, fn in (("guides_U", lambda c: Gn.guides("orig", "U", c)), (f"guides_{arm}_orig", lambda c: Gn.guides("orig", arm, c)),
                     (f"guides_{arm}_exact", lambda c: Gn.guides("exact", arm, c))):
        vals = []
        for i in range(15):
            with PA.DrHist(S.dr) as hh:
                torch.cuda.synchronize()
                fn(i % 2)
                torch.cuda.synchronize()
                k = hh.take()
            if i >= 3:
                vals.append(sum(e["exec_ms"] for e in k))
        dk[name] = float(np.median(vals))
    rec["drjit_device_ms"] = dk
    rec["vram"] = PA.vram(f"group_{arm}")
    del gU, gO, gX
    PA.release(S)
    return rec


def edits(S, N, rounds, warm):
    """SSS geometry and light edits: every call regenerates the transport of the other state (first use after invalidation)."""
    import core113 as K
    import desc_r116 as D
    import views_r116 as VW
    V = VW.load("sss")
    out = {}
    for name, a, b, camv in (("geometry", "SEQ_E_fresh_0_W0", "E_geo1", "E_geo1"), ("light", "F0_V0", "E_lgt1", "E_lgt1")):
        sts = [V[a], V[b]]
        cam = V[camv]["cam"]
        gU = RU.GraphU(N["U"])
        gO = R6.GraphT(N["T"])
        gX = RX.GraphX(N["T"])
        st = {"c": 0}

        def flip():
            st["c"] = 1 - st["c"]

        def run(arm):
            v = sts[st["c"]]
            tb, _ = S.cs.regenerate(v["g"], v["l"])
            ctx = D.Ctx116X(v["g"])
            L = K.PT.Lights(v["l"])
            comps = ctx.frame9_dev(L, cam, 4, C.seed("timing", 0, 4, st["c"]), tb["rep"])
            low, high = comps[0:3] + comps[3:6], comps[6:9]
            if arm == "U":
                g = ctx.guide_pass_u(cam, 4, material=True, scf=True, fused=True)
                gU.run(low, high, 4, g)
            elif arm == "T_orig":
                g = ctx.guide_pass_x(cam, 4, ("edir", "R1"), rep=tb["rep"], lights=L)
                gO.run(low, high, 4, g, g["x"])
            else:
                g = AQ.guide_pass_sss(ctx, cam, 4, ("edir", "R1"), tb["rep"], L, impl="fused")
                gX.run(low, high, 4, g, g["x"])
        fns = {f"edit_{arm}": PA.timed(lambda arm=arm: run(arm)) for arm in ("U", "T_orig", "T_exact")}
        fns["regen_only"] = PA.timed(lambda: S.cs.regenerate(sts[st["c"]]["g"], sts[st["c"]]["l"]))
        ts = PA.interleaved(fns, rounds, warm, random.Random(C.seed("timing", 0, 95, len(name))), flip)
        br = np.random.default_rng(C.seed("timing", 0, 96, len(name)))
        out[name] = {"wall": {k: PA.summ(v) for k, v in ts.items()}, "wall_raw_ms": ts,
                     "ratios": {f"edit_{g}_over_U": boot_ratio(ts[f"edit_{g}"], ts["edit_U"], br) for g in ("T_orig", "T_exact")},
                     "states": [a, b], "camera": camv}
        del gU, gO, gX
        PA.release(S)
    return out


def main(scene, resl, rounds, warm):
    S = PA.SceneSSS() if scene == "sss" else PA.SceneLR3()
    Gn = Gen(S)
    sidx = 0 if scene == "sss" else 1
    out = {"scene": scene, "info": S.info, "excl_before": T4.exclusive(), "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "checkpoints": {k: f"{k}{'' if scene == 'sss' else '_LR3'}_r0" for k in ("U", "G", "T")}}
    for res in resl:
        S.set_res(res)
        N = PA.nets(scene)
        G0 = {k: S.guides(k, 0) for k in ("U", "G", "T")}
        comps = S.frame(0, 4, C.seed("timing", sidx, 2, 0))
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        r = {"T": group(S, Gn, N, "T", res, rounds, warm, sidx, low, high, G0, True)}
        r["G"] = group(S, Gn, N, "G", res, rounds, warm, sidx, low, high, G0, False)
        out[f"{res[0]}x{res[1]}"] = r
        log(scene, res, {k: (round(v["ratio"], 3), round(v["lo95"], 3), round(v["hi95"], 3)) for k, v in r["T"]["ratios"].items() if "lo95" in v})
        del N
        PA.release(S)
    if scene == "sss":
        out["edits"] = edits(S, PA.nets("sss"), max(rounds // 2, 10), 2)
        out["regen_ms"] = S.regen(5)
    out["excl_after"] = T4.exclusive()
    out["clean"] = bool(out["excl_before"]["ok"] and out["excl_after"]["ok"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--res", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    resl = [tuple(int(x) for x in r.split("x")) for r in (a.res or (["512x512"] if a.scene == "sss" else ["640x360", "512x512", "1280x720"]))]
    (C.OUT / "timing").mkdir(parents=True, exist_ok=True)
    o = main(a.scene, resl, a.rounds, a.warm)
    C.write(C.OUT / "timing" / f"timing_{a.scene}{a.tag}.json", o)
    log("TIMING_COMPLETE", a.scene)
