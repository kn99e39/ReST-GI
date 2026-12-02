"""WL115 LR3 timing (LR3 env; Main RTX 5080; one process; exclusivity checked before / after each block as timing_r114).

At 640 x 360 (primary), 512 x 512 (shared with the controlled fixture) and 1280 x 720 (representative), cameras LF00 / LF01:
  components  medians of: native frame (frame9_dev) at spp 1 / 2 / 4 / 8; guide pass 4 x 4 with keys + SCF-9 + material (U),
              the same without SCF-9, SCF-9 alone; guide pass 8 x 8 + SCF-9 (R3U); U reconstruction (CUDA graph, packing
              included); R3U reconstruction (fused eager)
  static      frame (4 spp) + reconstruction, guides cached: R0, U_LR3_r0, R3U_LR3_r0
  moving      camera alternates every frame: frame (4 spp) + guides + reconstruction
LR3's native frame is the imported estimator's (unoptimized per-launch host path); its cost is reported, never attributed to the
reconstructor.

python timing_lr3_r115.py [--smoke]   -> OUT/timing/timing_lr3.json
"""
import argparse
import random
import time

import numpy as np
import torch

import common_r115 as C
import data_lr3_r115 as DL
import lr3_r115 as L3
import recon_r115 as RU
import surf_r115 as SF
import timing_r114 as T4
import views_r115 as VW

RESS = ((640, 360), (512, 512), (1280, 720))
log = T4.log


def main(smoke):
    import model105 as M
    M.FUSED = True
    V = VW.load("lr3")
    cams = (V["LF00"]["cam"], V["LF01"]["cam"])
    lr = DL.lr3_runtime()
    u = RU.load_am(C.MODELS / "U_LR3_r0.pt")
    r3 = RU.load_r3(C.MODELS / "R3U_LR3_r0.pt")
    rounds, warm = (3, 1) if smoke else (30, 5)
    rng = random.Random(C.seed("timing", 7, 0, 0))
    res_all = {"device": torch.cuda.get_device_name(0), "rounds": rounds, "warmup": warm, "models": ["U_LR3_r0", "R3U_LR3_r0"]}

    for res in RESS:
        b = 64 if res[0] * res[1] <= 330000 else 16
        sens = [L3.sensor(c, res) for c in cams]
        graph = RU.GraphU(u, H=res[1], W=res[0])

        def g4(i, scf=True):
            return lr.guide_pass(cams[i], res, 4, material=True, scf=scf, sens=sens[i])

        def g8(i):
            return lr.guide_pass(cams[i], res, 8, material=False, scf=True, sens=sens[i])

        cache4, cache8 = g4(0), g8(0)
        keys = cache4["keys"]
        wk = torch.empty((6, res[1], res[0]), dtype=torch.int32, device="cuda")
        so = torch.empty((9, res[1], res[0]), dtype=torch.float32, device="cuda")
        comps0 = lr.frame9_dev(cams[0], res, 4, 11, b=b, sens=sens[0])

        def components():
            sp = {f"frame_spp{s}": [] for s in (1, 2, 4, 8)}
            sp.update({"guides4_U": [], "guides4_noscf": [], "scf_only": [], "guides8_scf": [], "recon_U": [], "recon_R3U": []})
            for r in range(rounds + warm):
                order = list(sp)
                rng.shuffle(order)
                for k in order:
                    i = r % 2
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if k.startswith("frame_spp"):
                        lr.frame9_dev(cams[i], res, int(k[9:]), C.seed("timing", 7, 1, r), b=b, sens=sens[i])
                    elif k == "guides4_U":
                        g4(i)
                    elif k == "guides4_noscf":
                        g4(i, scf=False)
                    elif k == "scf_only":
                        SF.scf_triton(keys, out=so, work=wk)
                    elif k == "guides8_scf":
                        g8(i)
                    elif k == "recon_U":
                        graph.run(comps0[0:3] + comps0[3:6], comps0[6:9], 4, cache4)
                    elif k == "recon_R3U":
                        RU.run_r3u(r3, comps0, 4, cache8)
                    torch.cuda.synchronize()
                    if r >= warm:
                        sp[k].append(time.perf_counter() - t0)
            out = {k: 1000 * float(np.median(x)) for k, x in sp.items()}
            out["raw_ms"] = {k: [1000 * t for t in x] for k, x in sp.items()}
            out["overflow_frac"] = SF.overflow_fraction(keys)
            mem = {}
            for a in ("U", "R3U"):
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                if a == "U":
                    g = g4(1)
                    graph.run(comps0[0:3] + comps0[3:6], comps0[6:9], 4, g)
                else:
                    g = g8(1)
                    RU.run_r3u(r3, comps0, 4, g)
                torch.cuda.synchronize()
                mem[a] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            out["peak_alloc_MB_guides_plus_recon"] = mem
            return out

        def e2e(mode):
            def run():
                ts = {a: [] for a in ("R0", "U", "R3U")}
                for r in range(rounds + warm):
                    order = list(ts)
                    rng.shuffle(order)
                    i = r % 2 if mode == "moving" else 0
                    for a in order:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        comps = lr.frame9_dev(cams[i], res, 4, C.seed("timing", 7, 2, r), b=b, sens=sens[i])
                        if a == "U":
                            g = cache4 if mode == "static" else g4(i)
                            graph.run(comps[0:3] + comps[3:6], comps[6:9], 4, g)
                        elif a == "R3U":
                            g = cache8 if mode == "static" else g8(i)
                            RU.run_r3u(r3, comps, 4, g)
                        torch.cuda.synchronize()
                        if r >= warm:
                            ts[a].append(time.perf_counter() - t0)
                return {a: {"median_ms": 1000 * float(np.median(x)), "ms": [1000 * t for t in x]} for a, x in ts.items()}
            return run

        key = f"{res[0]}x{res[1]}"
        res_all[key] = {"components": T4.timed_block(components, f"components_{key}"),
                        "static": T4.timed_block(e2e("static"), f"static_{key}"),
                        "moving": T4.timed_block(e2e("moving"), f"moving_{key}")}
        c = res_all[key]["components"]["result"]
        log(key, {k: round(v, 2) for k, v in c.items() if isinstance(v, float)})
        del graph
        torch.cuda.empty_cache()
        L3.dr.flush_malloc_cache()
    res_all["clean"] = all(res_all[f"{r[0]}x{r[1]}"][b]["clean"] for r in RESS for b in ("components", "static", "moving"))
    C.write(C.OUT / "timing" / ("timing_lr3_smoke.json" if smoke else "timing_lr3.json"), res_all)
    log("TIMING_LR3_COMPLETE", res_all["clean"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args().smoke)
