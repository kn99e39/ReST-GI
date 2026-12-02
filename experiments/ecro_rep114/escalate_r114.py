"""WL114 precision-only reference escalation (protocol rep114.json references.escalation, declared before evidence):
a non-qualifying sealed view gets 32 additional blocks (blocks 32-63, same ref seed rule) combined with its first 32; its
quality items are then re-evaluated with unchanged sample seeds (eval_r114 --only TAG). Executed once; the first reference is
kept as <TAG>_blocks32.npz.

python escalate_r114.py TAG [TAG ...]
"""
import json
import os
import sys
import time

import numpy as np

import common_r114 as C
import refs_r114 as RF
import views_r114 as VW


def main(tags):
    import core113 as K
    import rt_r114 as R
    V = VW.load()
    cs = R.CarState("CAR1")
    d = C.OUT / "refs" / "CAR1"
    for tag in tags:
        v = V[tag]
        assert v["cls"] == "sealed"
        p = d / f"{tag}.npz"
        with np.load(p) as z:
            m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        nb0 = meta["blocks"]
        assert nb0 == 32, "escalation runs once, from 32 blocks"
        # running sums of the first nb0 blocks recovered from the stored mean and variance of the mean
        m15 = np.concatenate([m, m[0:3] + m[3:6], m[0:3] + m[3:6] + m[6:9]], 0)
        s1 = nb0 * m15
        s2 = nb0 * (var * (nb0 - 1) + m15 * m15)
        tb, _ = cs.regenerate(v["g"], v["l"])
        ctx = R.Ctx114(v["g"])
        L = K.PT.Lights(v["l"])
        t0 = time.perf_counter()
        seeds = []
        for b in range(nb0, 2 * nb0):
            s = RF.ref_seed(v["index"], b, "CAR1")
            seeds.append(s)
            x = ctx.frame9(L, v["cam"], RF.BLOCK_SPP, s, tb["rep"])
            q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)
            s1 += q
            s2 += q * q
        nb = 2 * nb0
        mm = s1 / nb
        vm = np.maximum(s2 / nb - mm * mm, 0.0) * nb / (nb - 1) / nb
        os.replace(p, d / f"{tag}_blocks32.npz")
        meta.update({"blocks": nb, "escalated_from": nb0, "seeds": meta["seeds"] + seeds,
                     "escalation_seconds": time.perf_counter() - t0})
        np.savez_compressed(d / f"{tag}.tmp.npz", mean=mm[:9].astype(np.float32), var=vm.astype(np.float32),
                            meta=np.array(json.dumps(meta)))
        os.replace(d / f"{tag}.tmp.npz", p)
        for q in (C.OUT / "eval" / "CAR1").glob(f"{tag}_spp*.json"):
            os.replace(q, q.with_name(q.stem + ".blocks32.json.bak"))
        print("ESCALATED", tag, nb, round(time.perf_counter() - t0, 1), flush=True)
        K.dr.flush_malloc_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
