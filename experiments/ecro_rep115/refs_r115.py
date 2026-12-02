"""WL115 controlled-fixture T_ECRO references for the NEW sealed views X00-X13 (candidate-independent; rendered before any
evaluation): refs_r114 statements unchanged (blocks of 8,192 spp of the native CAR1 frame, splitmix launches; per-pixel means
of the 9 components and variance of the mean of E1, E2, HIGH, LOW, TOTAL; 8 x 8 ROI record), 32 blocks, seeds
('ref' family, j // 10, j % 10, block) with j = the view's position 0..13 in X00-X13. Every other evaluation view reuses WL114's
references (OUT114/refs, read-only). Escalation (pre-declared, once): blocks 32-63 for a non-qualifying view.

python refs_r115.py [--only TAG ...] [--escalate TAG ...]    -> OUT/refs/CAR1/<TAG>.npz, OUT/refs/aux_<TAG>.npz
"""
import argparse
import json
import os
import time

import numpy as np

import common_r115 as C
import views_r115 as VW

BLOCK_SPP = 8192
NB = 32


def ref_seed(j, b):
    return C.seed("ref", j // 10, j % 10, b)


def main(only, escalate):
    import core113 as K
    import rt_r114 as R
    V = VW.load("sss")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "sealed115"]
    pos = {t: j for j, t in enumerate(tags)}
    if only:
        tags = [t for t in tags if t in only]
    if escalate:
        tags = [t for t in tags if t in escalate]
    d = C.OUT / "refs" / "CAR1"
    d.mkdir(parents=True, exist_ok=True)
    cs = R.CarState("CAR1")
    cur = None
    for tag in tags:
        v = V[tag]
        p, pa = d / f"{tag}.npz", C.OUT / "refs" / f"aux_{tag}.npz"
        if p.exists() and pa.exists() and not escalate:
            continue
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx114(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        cam = v["cam"]
        if not pa.exists():
            ax = ctx.aux(cam, tb["rep"], 8)
            tmp = pa.with_name(pa.stem + ".tmp.npz")
            np.savez_compressed(tmp, **ax)
            os.replace(tmp, pa)
        t0 = time.perf_counter()
        if escalate:
            with np.load(p) as z:
                m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
            nb0 = meta["blocks"]
            assert nb0 == NB, "escalation runs once, from 32 blocks"
            m15 = np.concatenate([m, m[0:3] + m[3:6], m[0:3] + m[3:6] + m[6:9]], 0)
            s1, s2 = nb0 * m15, nb0 * (var * (nb0 - 1) + m15 * m15)
            blocks = range(nb0, 2 * nb0)
            os.replace(p, d / f"{tag}_blocks32.npz")
        else:
            s1, s2 = np.zeros((15, C.RES, C.RES)), np.zeros((15, C.RES, C.RES))
            blocks, meta, nb0 = range(NB), None, 0
        seeds = []
        for b in blocks:
            x = ctx.frame9(L, cam, BLOCK_SPP, ref_seed(pos[tag], b), tb["rep"])
            q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)
            s1 += q
            s2 += q * q
            seeds.append(ref_seed(pos[tag], b))
        n = nb0 + len(blocks)
        mm = s1 / n
        vm = np.maximum(s2 / n - mm * mm, 0.0) * n / (n - 1) / n
        if meta is None:
            meta = {"tag": tag, "car": "CAR1", "blocks": n, "block_spp": BLOCK_SPP, "seeds": seeds, "cam": cam, "state": v["state"]}
        else:
            meta.update({"blocks": n, "escalated_from": nb0, "seeds": meta["seeds"] + seeds})
        meta["seconds"] = time.perf_counter() - t0
        tmp = d / f"{tag}.tmp.npz"
        np.savez_compressed(tmp, mean=mm[:9].astype(np.float32), var=vm.astype(np.float32), meta=np.array(json.dumps(meta)))
        os.replace(tmp, p)
        K.dr.flush_malloc_cache()
        print(time.strftime("%H:%M:%S"), "REF", tag, n, round(meta["seconds"], 1), flush=True)
    print("REFS_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--escalate", nargs="*")
    a = ap.parse_args()
    main(a.only, a.escalate)
