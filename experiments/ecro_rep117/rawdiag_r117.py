"""WL117 post hoc diagnostic (labeled; the frozen NATIVE_TRANSPORT_PRESERVATION mapping is not changed by it): the LR3 RAW-overhead
points are INCONCLUSIVE because Main's own native frame program has a bimodal wall-clock distribution (p10 ~1 ms, median ~6 ms at
640 x 360) and its A / A ratio interval exceeds 1.05. This run sizes the two modes at 640 x 360, 1 / 4 spp:
  interleaved  native_main (rt117_lr3.LR3.frame, scene sensor) / its A / A copy / the integrated RAW frame (same sensor), shuffled
  blocked      200 consecutive calls of each
  split        integrated RAW frame phases: frozen-program call (launch) | dr.eval + sync | torch hand-off
Exclusive GPU required (gate as timing_r117). -> OUT/rawdiag/rawdiag_lr3.json
"""
import json
import os
import random
import time

import numpy as np

import common_r117 as C


def main():
    import torch
    import rtlr3_r117 as L3
    import timing_r114 as T4
    import timing_r117 as TM
    g = TM.wait_exclusive(3600)
    rt = L3.Runtime((640, 360))
    lr = rt.lr
    sens0 = lr.scene.sensors()[0]
    k = [0]

    def seed():
        k[0] += 1
        return C.launch_seed_splitmix(C.seed("timing", 9, 0, 0), k[0])

    def nat(spp):
        return lambda: lr.frame(lr.Bd, spp, k[0] + 1)

    def raw(spp):
        def f():
            c = rt.frame(None, spp, seed(), sens=sens0)
            return c[0:3] + c[3:6], c[6:9]
        return f
    fns = {}
    for spp in (1, 4):
        nat(spp)()
        raw(spp)()
        fns[f"native_main_spp{spp}"] = TM.timed(nat(spp))
        fns[f"native_main_AA_spp{spp}"] = TM.timed(nat(spp))
        fns[f"raw_integrated_spp{spp}"] = TM.timed(raw(spp))
    out = {"gate": g, "excl_before": T4.exclusive(), "smi_before": TM.smi()}
    ts = TM.interleaved(fns, 200, 10, random.Random(C.seed("timing", 9, 1, 0)))
    out["interleaved"] = {a: TM.summ(v) for a, v in ts.items()}
    out["interleaved_raw_ms"] = ts
    blk = {}
    for a, f in fns.items():
        v = [f() for _ in range(200)]
        blk[a] = {"summary": TM.summ(v), "raw_ms": v}
    out["blocked"] = blk
    # phase split of the integrated frame (camera = scene sensor, 1 spp)
    ph = {"call_ms": [], "eval_sync_ms": [], "torch_ms": []}
    key = (1, True)
    W, H = rt.res
    for _ in range(200):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = rt._frames[key](lr.scene, lr.tabs(), lr.Bd, L3.dr.opaque(L3.mi.UInt64, int(seed())), sens0)
        t1 = time.perf_counter()
        L3.dr.eval(o)
        L3.dr.sync_thread()
        t2 = time.perf_counter()
        x = torch.stack([b.torch() for b in o]).view(9, H, W) * 1.0
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        ph["call_ms"].append(1e3 * (t1 - t0))
        ph["eval_sync_ms"].append(1e3 * (t2 - t1))
        ph["torch_ms"].append(1e3 * (t3 - t2))
    out["split_integrated_spp1"] = {a: TM.summ(v) for a, v in ph.items()}
    out["split_raw_ms"] = ph
    out["excl_after"] = T4.exclusive()
    out["smi_after"] = TM.smi()
    out["clean"] = bool(out["excl_before"]["ok"] and out["excl_after"]["ok"])
    (C.OUT / "rawdiag").mkdir(parents=True, exist_ok=True)
    (C.OUT / "rawdiag" / "rawdiag_lr3.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("RAWDIAG", out["clean"], {a: round(v["median"], 2) for a, v in out["interleaved"].items()},
          {a: (round(v["summary"]["median"], 2), round(v["summary"]["p10"], 2)) for a, v in blk.items()},
          {a: round(v["median"], 2) for a, v in out["split_integrated_spp1"].items()}, flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
