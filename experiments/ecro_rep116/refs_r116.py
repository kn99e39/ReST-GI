"""WL116 T_ECRO references for the NEW sealed views (candidate-independent; rendered before any WL116 final evidence).

--scene sss  (ECRO-CAR env): sealed116 Y00-Y13, refs_r115 statements unchanged (32 blocks of 8,192 spp of the native CAR1 frame,
             splitmix launches; per-pixel means of the 9 components, variance of the mean of E1, E2, HIGH, LOW, TOTAL; 8 x 8 ROI
             record), seeds ('ref' family, j // 10, j % 10, block), j = position 0..13 in Y00-Y13 -> OUT/refs/CAR1/<TAG>.npz.
--scene lr3  (TransGI env): final116 LG00-LG11 at 640 x 360, data_lr3_r115.refs statements (32 blocks of 4,096 spp; WL115 aux record)
             with seeds ('ref', 5 + j // 10, j % 10, block) -> OUT/lr3/refs/<TAG>.npz.
Escalation (pre-declared, once): --escalate TAG ...: blocks 32-63 with the same seed rule for a non-qualifying decision view.

python refs_r116.py --scene sss|lr3 [--only TAG ...] [--escalate TAG ...]
"""
import argparse
import json
import os
import time

import numpy as np

import common_r116 as C
import views_r116 as VW

NB_ = 32


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def accumulate(render, nb0, blocks, prev=None):
    """running sums of the 15 planes (9 components, LOW, TOTAL) over blocks; prev = (mean9, var15, n) to continue."""
    s1 = s2 = None
    if prev is not None:
        m, var, n0 = prev
        m15 = np.concatenate([m, m[0:3] + m[3:6], m[0:3] + m[3:6] + m[6:9]], 0)
        s1, s2 = n0 * m15, n0 * (var * (n0 - 1) + m15 * m15)
    seeds = []
    for b, sd in blocks:
        x = render(sd)
        q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)
        s1 = q if s1 is None else s1 + q
        s2 = q * q if s2 is None else s2 + q * q
        seeds.append(sd)
    n = nb0 + len(blocks)
    mm = s1 / n
    vm = np.maximum(s2 / n - mm * mm, 0.0) * n / (n - 1) / n
    return mm, vm, seeds, n


def save(p, mean, var, meta):
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, mean=mean[:9].astype(np.float32), var=var.astype(np.float32), meta=np.array(json.dumps(meta)))
    os.replace(tmp, p)


def sss(only, escalate):
    import core113 as K
    import rt_r114 as R
    V = VW.load("sss")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "sealed116"]
    pos = {t: j for j, t in enumerate(tags)}
    tags = [t for t in tags if (not only or t in only) and (not escalate or t in escalate)]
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
        j = pos[tag]
        render = lambda sd: ctx.frame9(L, cam, 8192, sd, tb["rep"])
        if escalate:
            with np.load(p) as z:
                m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
            assert meta["blocks"] == NB_
            blocks = [(b, C.seed("ref", j // 10, j % 10, b)) for b in range(NB_, 2 * NB_)]
            mm, vm, seeds, n = accumulate(render, NB_, blocks, (m, var, NB_))
            os.replace(p, d / f"{tag}_blocks{NB_}.npz")
            meta.update({"blocks": n, "escalated_from": NB_, "seeds": meta["seeds"] + seeds})
        else:
            blocks = [(b, C.seed("ref", j // 10, j % 10, b)) for b in range(NB_)]
            mm, vm, seeds, n = accumulate(render, 0, blocks)
            meta = {"tag": tag, "car": "CAR1", "blocks": n, "block_spp": 8192, "seeds": seeds, "cam": cam, "state": v["state"]}
        meta["seconds"] = time.perf_counter() - t0
        save(p, mm, vm, meta)
        K.dr.flush_malloc_cache()
        log("REF", tag, n, round(meta["seconds"], 1))


def lr3(only, escalate):
    import data_lr3_r115 as DL
    import lr3_r115 as A
    V = VW.load("lr3")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "final116"]
    pos = {t: j for j, t in enumerate(tags)}
    tags = [t for t in tags if (not only or t in only) and (not escalate or t in escalate)]
    res = C.C5.LR3_RES
    d = C.OUT / "lr3" / "refs"
    d.mkdir(parents=True, exist_ok=True)
    lr = A.LR3(C.C5.LR3_XML)
    with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
        lr.set_table(np.ascontiguousarray(z["B"], np.float32))
    for tag in tags:
        cam = V[tag]["cam"]
        p, pa = d / f"{tag}.npz", d / f"aux_{tag}.npz"
        if p.exists() and pa.exists() and not escalate:
            continue
        gd, aux, sens = DL.guides(lr, cam, eval_aux=not pa.exists(), res=res)
        if aux is not None:
            tmp = pa.with_name(pa.stem + ".tmp.npz")
            np.savez_compressed(tmp, **aux)
            os.replace(tmp, pa)
        t0 = time.perf_counter()
        j = pos[tag]
        render = lambda sd: lr.frame9(cam, res, DL.BLOCK_SPP, sd, b=64, sens=sens)
        if escalate:
            with np.load(p) as z:
                m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
            assert meta["blocks"] == NB_
            blocks = [(b, C.seed("ref", 5 + j // 10, j % 10, b)) for b in range(NB_, 2 * NB_)]
            mm, vm, seeds, n = accumulate(render, NB_, blocks, (m, var, NB_))
            os.replace(p, d / f"{tag}_blocks{NB_}.npz")
            meta.update({"blocks": n, "escalated_from": NB_, "seeds": meta["seeds"] + seeds})
        else:
            blocks = [(b, C.seed("ref", 5 + j // 10, j % 10, b)) for b in range(NB_)]
            mm, vm, seeds, n = accumulate(render, 0, blocks)
            meta = {"tag": tag, "blocks": n, "block_spp": DL.BLOCK_SPP, "seeds": seeds, "cam": cam, "res": list(res),
                    "table_sha256": C.sha(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz")}
        meta["seconds"] = time.perf_counter() - t0
        save(p, mm, vm, meta)
        A.dr.flush_malloc_cache()
        log("REF", tag, n, round(meta["seconds"], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--escalate", nargs="*")
    a = ap.parse_args()
    (sss if a.scene == "sss" else lr3)(a.only, a.escalate)
    log("REFS_COMPLETE", a.scene)
