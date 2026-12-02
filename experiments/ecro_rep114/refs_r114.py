"""WL114 T_ECRO references (candidate-independent; rendered before any evaluation of a reconstructor on these views).

Per evaluation view (dev / hist / held / sealed / edit_base / edited) and transport checkpoint (CAR1; CAR2 on the CAR2
subset): nb independent blocks of 8,192 spp of the native frame (splitmix launches, ref seed family), per-pixel means of
the 9 component channels and the variance of the MEAN (from the block means) of E1, E2, HIGH, LOW, TOTAL.
Also, once per view: the 8 x 8 ROI record (rt_r114 aux: geometry, material, CAR cell / patch / bin ids of CAR1's
representation) and the deterministic primary-vertex CAR1 GI readout P_gi (core113 prior_pass, 4 x 4 lattice; used only by
the post hoc representation-coupling witness, never by a reconstructor).

python refs_r114.py [--car CAR1|CAR2] [--only TAG ...] [--smoke]  -> OUT/refs/<CAR>/<TAG>.npz, OUT/refs/aux_<TAG>.npz
"""
import argparse
import os
import time

import numpy as np

import common_r114 as C
import views_r114 as VW

BLOCK_SPP = 8192
NBLK = {"sealed": 32, "hist": 32, "dev": 16, "held": 16, "edited": 16, "edit_base": 16}
CAR2_SET = ("S00", "S02", "S04", "S06", "S08", "S10", "S12")
ORDER = ("dev", "sealed", "hist", "held", "edit_base", "edited")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ref_seed(idx, blk, car):
    return C.seed("ref", idx // 10 + (5 if car == "CAR2" else 0), idx % 10, blk) if idx < 50 else \
        C.seed("ref", (idx - 50) // 10 + (5 if car == "CAR2" else 0), 10 + (idx - 50) % 10, blk)


def main(car, only, smoke):
    import core113 as K
    import rt_r114 as R
    V = VW.load()
    tags = [t for t, v in sorted(V.items(), key=lambda kv: (ORDER.index(kv[1]["cls"]) if kv[1]["cls"] in ORDER else 99,
                                                            kv[1]["index"])) if v["cls"] in ORDER]
    if car == "CAR2":
        tags = [t for t in tags if t in CAR2_SET]
    if only:
        tags = [t for t in tags if t in only]
    d = C.OUT / "refs" / car
    d.mkdir(parents=True, exist_ok=True)
    cs = R.CarState(car)
    cur, ctx, tb = None, None, None
    for tag in tags:
        v = V[tag]
        p = d / f"{tag}.npz"
        pa = C.OUT / "refs" / f"aux_{tag}.npz"
        if p.exists() and (car != "CAR1" or pa.exists()):
            continue
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx114(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        cam = v["cam"]
        if car == "CAR1" and not pa.exists():
            ax = ctx.aux(cam, tb["rep"], 8)
            pp = ctx.prior_pass(dict(cam), C.RES, {"P": tb["rep"]}, 4)
            ax["P_gi"] = pp["P"].transpose(2, 0, 1).astype(np.float32)
            tmp = pa.with_name(pa.stem + ".tmp.npz")
            np.savez_compressed(tmp, **ax)
            os.replace(tmp, pa)
        if p.exists():
            continue
        nb = 2 if smoke else NBLK[v["cls"]]
        spp = 256 if smoke else BLOCK_SPP
        t0 = time.perf_counter()
        s1 = np.zeros((15, C.RES, C.RES))
        s2 = np.zeros((15, C.RES, C.RES))
        for b in range(nb):
            x = ctx.frame9(L, cam, spp, ref_seed(v["index"], b, car), tb["rep"])
            q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)      # e1 e2 hi low total
            s1 += q
            s2 += q * q
        m = s1 / nb
        var_mean = np.maximum(s2 / nb - m * m, 0.0) * nb / (nb - 1) / nb
        meta = {"tag": tag, "car": car, "blocks": nb, "block_spp": spp, "seconds": time.perf_counter() - t0,
                "seeds": [ref_seed(v["index"], b, car) for b in range(nb)], "cam": cam, "state": v["state"]}
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, mean=m[:9].astype(np.float32), var=var_mean.astype(np.float32),
                            meta=np.array(__import__("json").dumps(meta)))
        os.replace(tmp, p)
        K.dr.flush_malloc_cache()
        log("REF", car, tag, nb, round(meta["seconds"], 1))
    log("REFS_COMPLETE", car)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", default="CAR1", choices=("CAR1", "CAR2"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.car, a.only, a.smoke)
