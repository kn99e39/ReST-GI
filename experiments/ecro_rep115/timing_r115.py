"""WL115 controlled-fixture timing on the Main RTX 5080 (one process; exclusivity checked before / after each block; WL114
timing statements, timing_r114).

Arms: R0, R3C_r0 (WL114), M_r0 (WL114 M = M-fixed), U_r0 (WL115). Realizations of an architecture have identical cost.
Blocks:
  static     camera / state fixed, guides cached: native frame (frame9_dev) + reconstruction (CUDA graph) to a resident output
  moving     camera alternates every frame: guide acquisition every frame (M: WL114 4 x 4 guide pass with the 9 coverage
             slots + material; U: the same pass with the key buffer and SCF-9 instead of the coverage slots; R3C: 8 x 8) +
             frame + reconstruction
  edit       geometry alternates F0 <-> SEQ_A_lift_3: native regeneration + scene context + guides + frame + reconstruction
             (regeneration is the renderer's, never attributed to the reconstructor)
  components medians: frame, guide pass M (coverage + material), guide pass U (keys + SCF-9 + material), SCF-9 alone,
             reconstruction (graph) per arm, packing included; peak memory per arm
gate       (before final training; M_r0 weights in both the M and the U graph: cost does not depend on weights): the
           camera-changing subsystem (guides + reconstruction) U / M and the static reconstruction U / M; the pre-declared
           cost-futility gate is 1.15 on both.

python timing_r115.py [--gate] [--smoke]   -> OUT/timing/timing.json | OUT/stageC/cost_gate.json
"""
import argparse
import random
import time

import numpy as np
import torch

import common_r115 as C
import recon_r114 as RP
import recon_r115 as RU
import timing_r114 as T4

SPP = (1, 2, 3, 4, 6, 8, 12)
log = T4.log


def main(gate, smoke):
    import core113 as K
    import rt_r115 as R
    import model105 as M
    M.FUSED = True
    V = {v["key"]: v for v in K.views().values()}
    v0, vE = V["F0"], V["SEQ_A_lift_3"]
    cams = (dict(K.views()["F0_V0"]["cam"]), dict(K.views()["F0_H1"]["cam"]))
    md4 = C.MODELS114
    m_net = RP.load_am(md4 / "M_r0.pt")
    u_net = RU.load_am((md4 / "M_r0.pt") if gate else (C.MODELS / "U_r0.pt"))
    graphs = {"M_r0": RP.GraphAM(m_net, "M"), "U_r0": RU.GraphU(u_net)}
    arms = ("R0", "M_r0", "U_r0") if gate else ("R0", "R3C_r0", "M_r0", "U_r0")
    r3 = None if gate else RP.load_r3(md4 / "R3C_r0.pt")
    cs = R.CarState("CAR1")
    tb, _ = cs.regenerate(v0["g"], v0["l"])
    ctx = R.Ctx115(v0["g"])
    L = K.PT.Lights(v0["l"])
    rounds, warm = (3, 1) if smoke else (30, 5)
    rng = random.Random(C.seed("timing", 9, 0, 0))

    def guides_for(arm, cam, c):
        if arm == "R3C_r0":
            return {"g8": c.guide_pass(cam, 8, material=False)}
        if arm == "M_r0":
            return {"g4": c.guide_pass(cam, 4, material=True)}
        if arm == "U_r0":
            return {"g4": c.guide_pass_u(cam, 4, material=True, cover=False, scf=True)}
        return {}

    def recon(arm, comps, spp, g):
        if arm == "R0":
            return comps[0:3] + comps[3:6] + comps[6:9]
        if arm == "R3C_r0":
            lo, hi = RP.run_r3(r3, comps, spp, g["g8"])
            return lo + hi
        lo, hi = graphs[arm].run(comps[0:3] + comps[3:6], comps[6:9], spp, g["g4"])
        return lo + hi

    cache = {a: guides_for(a, cams[0], ctx) for a in arms}

    def one(arm, spp, s, mode, state):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c, rep = state["ctx"], state["rep"]
        if mode == "edit":
            g = vE if state["flip"] else v0
            c = R.Ctx115(g["g"])
            tb_, _ = cs.regenerate(g["g"], g["l"])
            rep = tb_["rep"]
        cam = cams[state["cam"]] if mode != "edit" else cams[0]
        comps = c.frame9_dev(L, cam, spp, s, rep)
        g = cache[arm] if mode == "static" else guides_for(arm, cam, c)
        recon(arm, comps, spp, g)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def subsystem(arm, cam, comps, spp):
        """camera-changing reconstruction subsystem: guide acquisition + reconstruction (frame excluded)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = guides_for(arm, cam, ctx)
        recon(arm, comps, spp, g)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def block(mode, spps):
        def run():
            out = {}
            for spp in spps:
                state = {"ctx": ctx, "rep": tb["rep"], "cam": 0, "flip": False}
                for a in arms:
                    for w in range(warm):
                        one(a, spp, C.seed("timing", 1, SPP.index(spp), w), mode, state)
                ts = {a: [] for a in arms}
                for r in range(rounds):
                    order = list(arms)
                    rng.shuffle(order)
                    if mode == "moving":
                        state["cam"] = r % 2
                    if mode == "edit":
                        state["flip"] = bool(r % 2)
                    for a in order:
                        ts[a].append(one(a, spp, C.seed("timing", 2 + ["static", "moving", "edit"].index(mode), SPP.index(spp), r),
                                         mode, state))
                out[str(spp)] = {a: {"median_ms": 1000 * float(np.median(x)), "ms": [1000 * t for t in x]} for a, x in ts.items()}
                log(mode, spp, {a: round(out[str(spp)][a]["median_ms"], 2) for a in arms})
            return out
        return run

    def components():
        sp = {"frame": [], "guides4_M": [], "guides4_U": [], "guides4_geom_only": [], "scf_only": [], "guides8": [],
              "recon_M": [], "recon_U": [], "sub_M": [], "sub_U": []}
        if not gate:
            sp["recon_R3C"] = []
        comps = ctx.frame9_dev(L, cams[0], 4, C.seed("timing", 8, 0, 0), tb["rep"])
        keys = cache["U_r0"]["g4"]["keys"]
        import surf_r115 as SF
        wk = torch.empty((6, C.RES, C.RES), dtype=torch.int32, device="cuda")
        so = torch.empty((9, C.RES, C.RES), dtype=torch.float32, device="cuda")
        for r in range(rounds):
            order = list(sp)
            rng.shuffle(order)
            for k in order:
                cam = cams[r % 2]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if k == "frame":
                    ctx.frame9_dev(L, cams[0], 4, C.seed("timing", 8, 1, r), tb["rep"])
                elif k == "guides4_M":
                    ctx.guide_pass(cam, 4, material=True)
                elif k == "guides4_U":
                    ctx.guide_pass_u(cam, 4, material=True, cover=False, scf=True)
                elif k == "guides4_geom_only":
                    ctx.guide_pass_u(cam, 4, material=True, cover=False, scf=False)
                elif k == "scf_only":
                    SF.scf_triton(keys, out=so, work=wk)
                elif k == "guides8":
                    ctx.guide_pass(cam, 8, material=False)
                elif k == "recon_M":
                    recon("M_r0", comps, 4, cache["M_r0"])
                elif k == "recon_U":
                    recon("U_r0", comps, 4, cache["U_r0"])
                elif k == "recon_R3C":
                    recon("R3C_r0", comps, 4, cache["R3C_r0"])
                elif k == "sub_M":
                    subsystem("M_r0", cam, comps, 4)
                elif k == "sub_U":
                    subsystem("U_r0", cam, comps, 4)
                torch.cuda.synchronize()
                sp[k].append(time.perf_counter() - t0)
        out = {k: 1000 * float(np.median(x)) for k, x in sp.items()}
        out["raw_ms"] = {k: [1000 * t for t in x] for k, x in sp.items()}
        out["ratio_sub_U_over_M"] = out["sub_U"] / out["sub_M"]
        out["ratio_recon_U_over_M"] = out["recon_U"] / out["recon_M"]
        boot = np.random.default_rng(C.seed("timing", 9, 9, 9))
        su, sm = np.array(sp["sub_U"]), np.array(sp["sub_M"])
        bs = [np.median(boot.choice(su, len(su))) / np.median(boot.choice(sm, len(sm))) for _ in range(2000)]
        out["ratio_sub_U_over_M_boot95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        mem = {}
        for a in arms:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            g = guides_for(a, cams[1], ctx)
            recon(a, comps, 4, g)
            torch.cuda.synchronize()
            mem[a] = {"peak_alloc_MB_guides_plus_recon": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
        out["torch_peak_memory"] = mem
        out["nvidia_smi"] = T4.gpu_state()
        return out

    res = {"device": torch.cuda.get_device_name(0), "rounds": rounds, "warmup": warm, "gate": gate}
    if gate:
        res["components"] = T4.timed_block(components, "components")
        res["static"] = T4.timed_block(block("static", (4,)), "static")
        res["moving"] = T4.timed_block(block("moving", (4,)), "moving")
        c = res["components"]["result"]
        res["gate"] = {"sub_ratio": c["ratio_sub_U_over_M"], "recon_ratio": c["ratio_recon_U_over_M"],
                       "moving_e2e_ratio": res["moving"]["result"]["4"]["U_r0"]["median_ms"] / res["moving"]["result"]["4"]["M_r0"]["median_ms"],
                       "static_e2e_ratio": res["static"]["result"]["4"]["U_r0"]["median_ms"] / res["static"]["result"]["4"]["M_r0"]["median_ms"],
                       "limit": 1.15}
        res["gate"]["futile"] = bool(res["gate"]["sub_ratio"] > 1.15 or res["gate"]["recon_ratio"] > 1.15)
        res["clean"] = all(res[k]["clean"] for k in ("components", "static", "moving"))
        C.write(C.OUT / "stageC" / ("cost_gate_smoke.json" if smoke else "cost_gate.json"), res)
        log("GATE", res["gate"], "clean", res["clean"])
        return
    res["static"] = T4.timed_block(block("static", SPP), "static")
    res["moving"] = T4.timed_block(block("moving", SPP), "moving")
    res["edit"] = T4.timed_block(block("edit", (1, 4, 12)), "edit")
    res["components"] = T4.timed_block(components, "components")
    C.write(C.OUT / "timing" / ("timing_smoke.json" if smoke else "timing.json"), res)
    log("TIMING_COMPLETE", {k: res[k]["clean"] for k in ("static", "moving", "edit", "components")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.gate, a.smoke)
