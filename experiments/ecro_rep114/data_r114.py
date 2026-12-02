"""WL114 training / validation data on the current renderer (CAR1, native frame, splitmix launch seeds). Common to every arm.

Per train / val view (views_r114):
  guides   sub-4 guides + material descriptor (CT-AK arms A / M) and sub-8 guides (R3-current), rt_r114.guide_pass
  ladder   (12, 2, 9, H, W) fp16: component means at spp 2^l, l = 0..11, two independent replicates (WL111 ladder contract)
  target   (9, H, W) fp32: 4,096-spp component means (T_ECRO training target; independent seed family)
  r3       (3, 4, 9, H, W) fp16: spp 4 / 16 / 32 x 4 replicates (WL105 R3 training contract)
Seeds: ladder (idx // 10, (idx % 10) * 10 + rep, level); r3data (idx // 10, (idx % 10) * 10 + rep, spp_index);
target (idx // 10, idx % 10, 0); idx = the view's global index in views114.json.

python data_r114.py [--only TAG ...] [--smoke]       -> OUT/data/<TAG>_{guides,ladder,target,r3}.npz + data_manifest.json
"""
import argparse
import os
import time

import numpy as np

import common_r114 as C
import views_r114 as VW

D = C.OUT / "data"
R3_SPP = (4, 16, 32)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(path, **arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def main(only, smoke):
    import core113 as K
    import rt_r114 as R
    D.mkdir(parents=True, exist_ok=True)
    V = VW.load()
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("train", "val")]
    if only:
        tags = [t for t in tags if t in only]
    cs = R.CarState("CAR1")
    cur, ctx, tb = None, None, None
    levels = 4 if smoke else 12
    for tag in tags:
        v = V[tag]
        idx = v["index"]
        if all((D / f"{tag}_{k}.npz").exists() for k in ("guides", "ladder", "target", "r3")):
            continue
        t0 = time.perf_counter()
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx114(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        cam = v["cam"]
        if not (D / f"{tag}_guides.npz").exists():
            g4 = R.to_np(ctx.guide_pass(cam, 4, material=True))
            g8 = R.to_np(ctx.guide_pass(cam, 8, material=False))
            save(D / f"{tag}_guides.npz", **{f"g4_{k}": x for k, x in g4.items()}, **{f"g8_{k}": x for k, x in g8.items()})
        if not (D / f"{tag}_ladder.npz").exists():
            lad = np.zeros((levels, 2, 9, C.RES, C.RES), np.float16)
            for lv in range(levels):
                for rep in range(2):
                    s = C.seed("ladder", idx // 10, (idx % 10) * 10 + rep, lv)
                    lad[lv, rep] = ctx.frame9(L, cam, 2 ** lv, s, tb["rep"]).astype(np.float16)
            save(D / f"{tag}_ladder.npz", comps=lad)
        if not (D / f"{tag}_r3.npz").exists():
            r3 = np.zeros((3, 4, 9, C.RES, C.RES), np.float16)
            for si, spp in enumerate(R3_SPP):
                for rep in range(4):
                    r3[si, rep] = ctx.frame9(L, cam, spp, C.seed("r3data", idx // 10, (idx % 10) * 10 + rep, si),
                                             tb["rep"]).astype(np.float16)
            save(D / f"{tag}_r3.npz", comps=r3)
        if not (D / f"{tag}_target.npz").exists():
            tg = ctx.frame9(L, cam, 64 if smoke else 4096, C.seed("target", idx // 10, idx % 10, 0), tb["rep"])
            save(D / f"{tag}_target.npz", comp=tg.astype(np.float32))
        K.dr.flush_malloc_cache()
        log("DATA", tag, round(time.perf_counter() - t0, 1))
    man = {p.name: C.sha(p) for p in sorted(D.glob("*.npz")) if ".tmp" not in p.name}
    C.write(D / "data_manifest.json", {"files": man, "views_sha256": C.sha(VW.PATH), "smoke": smoke})
    log("DATA_COMPLETE", len(man))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.only, a.smoke)
