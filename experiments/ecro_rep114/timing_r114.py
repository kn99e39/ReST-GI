"""WL114 timing on the Main RTX 5080 (protocol rep114.json timing; one process; exclusivity checked before / after each block).

Blocks: static (guides cached), moving (camera alternates; guides every frame), edit (geometry alternates F0 <->
SEQ_A_lift_3; native regeneration + scene context + guides every frame), components (spans), memory.
Arms: R0, R3C_r0, A_r0, M_r0.

python timing_r114.py [--smoke]      -> OUT/timing/timing.json
"""
import argparse
import os
import random
import subprocess
import time

import numpy as np
import torch

import common_r114 as C
import recon_r114 as RP

SPP = (1, 2, 3, 4, 6, 8, 12)
ARMS = ("R0", "R3C_r0", "A_r0", "M_r0")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout.strip()
    return q


def other_python():
    out = subprocess.run(["tasklist", "/fi", "imagename eq python.exe", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout
    pids = [int(r.split('","')[1]) for r in out.strip().splitlines() if r.startswith('"python')]
    mine = {os.getpid(), os.getppid()}
    return [p for p in pids if p not in mine]


def exclusive():
    utils = []
    for _ in range(5):
        utils.append(float(gpu_state().split(",")[0]))
        time.sleep(0.4)
    others = other_python()
    return {"util_median": float(np.median(utils)), "other_python": others,
            "ok": float(np.median(utils)) <= 10.0 and not others, "gpu": gpu_state()}


def timed_block(fn, label):
    for attempt in range(3):
        torch.cuda.synchronize()
        before = exclusive()
        res = fn()
        torch.cuda.synchronize()
        after = exclusive()
        rec = {"label": label, "attempt": attempt, "before": before, "after": after, "clean": before["ok"] and after["ok"],
               "result": res}
        if rec["clean"]:
            return rec
        log("CONTAMINATED", label, before, after)
        time.sleep(30)
    return rec


def main(smoke):
    import core113 as K
    import rt_r114 as R
    import views_r114 as VW
    import model105 as M
    M.FUSED = True
    V = {v["key"]: v for v in K.views().values()}
    v0 = V["F0"]
    vE = V["SEQ_A_lift_3"]
    cams = (dict(K.views()["F0_V0"]["cam"]), dict(K.views()["F0_H1"]["cam"]))
    md = C.MODELS
    r3 = RP.load_r3(md / "R3C_r0.pt")
    nets = {a: RP.load_am(md / f"{a}_r0.pt") for a in ("A", "M")}
    graphs = {a: RP.GraphAM(nets[a], a) for a in ("A", "M")}
    cs = R.CarState("CAR1")
    tb, _ = cs.regenerate(v0["g"], v0["l"])
    ctx = R.Ctx114(v0["g"])
    L = K.PT.Lights(v0["l"])
    rounds, warm = (3, 1) if smoke else (30, 5)
    rng = random.Random(C.seed("timing", 9, 0, 0))

    def guides_for(arm, cam, c):
        if arm == "R3C_r0":
            return {"g8": c.guide_pass(cam, 8, material=False)}
        if arm == "A_r0":
            g = c.guide_pass(cam, 4, material=False)
            g["alb"] = torch.zeros(3, C.RES, C.RES, device="cuda")
            g["alb_std"] = torch.zeros(C.RES, C.RES, device="cuda")
            return {"g4": g}
        if arm == "M_r0":
            return {"g4": c.guide_pass(cam, 4, material=True)}
        return {}

    def recon(arm, comps, spp, g):
        if arm == "R0":
            return comps[0:3] + comps[3:6] + comps[6:9]
        if arm == "R3C_r0":
            lo, hi = RP.run_r3(r3, comps, spp, g["g8"])
            return lo + hi
        lo, hi = graphs[arm[0]].run(comps[0:3] + comps[3:6], comps[6:9], spp, g["g4"])
        return lo + hi

    cache = {a: guides_for(a, cams[0], ctx) for a in ARMS}

    def frame(c, cam, spp, s, rep):
        return c.frame9_dev(L, cam, spp, s, rep)

    def one(arm, spp, s, mode, state):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c, rep = state["ctx"], state["rep"]
        if mode == "edit":
            g = vE if state["flip"] else v0
            c = R.Ctx114(g["g"])
            tb_, _ = cs.regenerate(g["g"], g["l"])
            rep = tb_["rep"]
        cam = cams[state["cam"]] if mode != "edit" else cams[0]
        comps = frame(c, cam, spp, s, rep)
        g = cache[arm] if mode == "static" else guides_for(arm, cam, c)
        y = recon(arm, comps, spp, g)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def block(mode):
        def run():
            out = {}
            for spp in SPP:
                state = {"ctx": ctx, "rep": tb["rep"], "cam": 0, "flip": False}
                for a in ARMS:
                    for w in range(warm):
                        one(a, spp, C.seed("timing", 1, SPP.index(spp), w), mode, state)
                ts = {a: [] for a in ARMS}
                for r in range(rounds):
                    order = list(ARMS)
                    rng.shuffle(order)
                    if mode == "moving":
                        state["cam"] = r % 2
                    if mode == "edit":
                        state["flip"] = bool(r % 2)
                    for a in order:
                        ts[a].append(one(a, spp, C.seed("timing", 2 + ["static", "moving", "edit"].index(mode), SPP.index(spp), r), mode, state))
                out[str(spp)] = {a: {"median_ms": 1000 * float(np.median(x)), "ms": [1000 * t for t in x]} for a, x in ts.items()}
                log(mode, spp, {a: round(out[str(spp)][a]["median_ms"], 2) for a in ARMS})
            return out
        return run

    res = {"device": torch.cuda.get_device_name(0), "rounds": rounds, "warmup": warm}
    res["static"] = timed_block(block("static"), "static")
    res["moving"] = timed_block(block("moving"), "moving")
    res["edit"] = timed_block(block("edit"), "edit")

    def components():
        out = {}
        sp = {"frame": [], "guides4_geom": [], "guides4_material": [], "guides8": [], "recon_A": [], "recon_M": [], "recon_R3C": [],
              "regen_scene_ctx": [], "regen_tables": [], "frame_host_copy": []}
        phases = []
        for r in range(rounds):
            comps = None
            for k in sp:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if k == "frame":
                    comps = ctx.frame9_dev(L, cams[0], 4, C.seed("timing", 8, 0, r), tb["rep"])
                elif k == "guides4_geom":
                    ctx.guide_pass(cams[r % 2], 4, material=False)
                elif k == "guides4_material":
                    ctx.guide_pass(cams[r % 2], 4, material=True)
                elif k == "guides8":
                    ctx.guide_pass(cams[r % 2], 8, material=False)
                elif k == "recon_A":
                    recon("A_r0", comps, 4, cache["A_r0"])
                elif k == "recon_M":
                    recon("M_r0", comps, 4, cache["M_r0"])
                elif k == "recon_R3C":
                    recon("R3C_r0", comps, 4, cache["R3C_r0"])
                elif k == "regen_scene_ctx":
                    R.Ctx114(vE["g"] if r % 2 else v0["g"])
                elif k == "regen_tables":
                    _, tm = cs.regenerate(vE["g"] if r % 2 else v0["g"], v0["l"])
                    phases.append(tm)
                elif k == "frame_host_copy":
                    comps.cpu()
                torch.cuda.synchronize()
                sp[k].append(time.perf_counter() - t0)
        cs.regenerate(v0["g"], v0["l"])
        out = {k: 1000 * float(np.median(x)) for k, x in sp.items()}
        out["material_increment_ms"] = out["guides4_material"] - out["guides4_geom"]
        out["regen_phases_median_ms"] = {k: 1000 * float(np.median([p[k] for p in phases])) for k in phases[0]}
        mem = {}
        for a in ARMS:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            comps = ctx.frame9_dev(L, cams[0], 4, 1, tb["rep"])
            recon(a, comps, 4, cache[a])
            torch.cuda.synchronize()
            mem[a] = {"peak_alloc_MB": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
        out["torch_peak_memory"] = mem
        out["nvidia_smi_memory_used_MB"] = gpu_state().split(",")[-1]
        return out

    res["components"] = timed_block(components, "components")
    C.write(C.OUT / "timing" / ("timing_smoke.json" if smoke else "timing.json"), res)
    log("TIMING_COMPLETE", {k: res[k]["clean"] for k in ("static", "moving", "edit", "components")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.smoke)
