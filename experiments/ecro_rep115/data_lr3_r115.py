"""WL115 LR3 (practical scene) reconstruction data and references (LR3 env: Mitsuba 3.6.4 TransGI venv; transport frozen).

Table: VDEN F_10202 for the scene area light, regenerated once from the authenticated checkpoint (eval114c statements) and
compared with WL114C's stored table; stored as OUT/lr3/table_F_10202.npz (every LR3 frame reads it).
Per train / val view (the WL114 training-data contract, at 640 x 360):
  guides   g4: keys (16,H,W) int16, scf, normal, depth, valid_frac, alb, alb_std; g8: scf (m = 64), normal, depth, valid_frac
  ladder   (12, 2, 9, H, W) fp16: native frames at spp 2^l, l = 0..11, two replicates (independent seeds per level)
  target   (9, H, W) fp32: 4,096 spp (independent seed family)
  r3       (3, 4, 9, H, W) fp16: spp 4 / 16 / 32 x 4 replicates (R3U contract)
Per evaluation view (dev / final / hist): T_ECRO = nb blocks of 4,096 spp (final 32, dev / hist 16), per-pixel means of the 9
components and the variance of the mean of E1, E2, HIGH, LOW, TOTAL; the 8 x 8 ROI record (ids, geometry, material).
Seeds: ladder (i // 10, (i % 10) * 10 + rep, level), r3 (i // 10, (i % 10) * 10 + rep, si), target (i // 10, i % 10, 0),
ref ('ref' family, 2 + i // 10, i % 10, block); i = the view's index in lr3_115.json; splitmix64 launches.

python data_lr3_r115.py table | data [--only ...] | refs [--only ...] [--blocks-from 32]
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np

import common_r115 as C
import views_r115 as VW

D = C.OUT / "lr3"
RES = C.LR3_RES
BLOCK_SPP = 4096
NBLK = {"final": 32, "dev": 16, "hist": 16}
R3_SPP = (4, 16, 32)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(path, **arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def ref_seed(i, b):
    return C.seed("ref", 2 + i // 10, i % 10, b)          # i <= 64 -> i0 in 2..8 (SSS sealed115 refs use i0 0..1)


def lr3_runtime():
    import lr3_r115 as L3
    lr = L3.LR3(C.LR3_XML)
    tp = D / f"table_{C.LR3_PRIMARY}.npz"
    with np.load(tp) as z:
        lr.set_table(z["B"])
    return lr


def table():
    import lr3_r115 as L3
    D.mkdir(parents=True, exist_ok=True)
    lr = L3.LR3(C.LR3_XML)
    mdir = C.LR3_VDEN / C.LR3_PRIMARY
    B, s = L3.LR3.table_from_checkpoint(lr.ctx, mdir, C.LR3_DATA)
    st = np.load(C.LR3_EVAL114C / f"table_VDEN_{C.LR3_PRIMARY}.npz")
    rec = {"checkpoint": str(mdir / "model.pt"), "checkpoint_sha256": C.sha(mdir / "model.pt"),
           "geometry_sha256": C.sha(C.LR3_DATA / "geometry.npz"), "xml": C.LR3_XML, "xml_sha256": C.sha(C.LR3_XML),
           "table_rel_l1_vs_wl114c_stored": float(np.abs(B - st["B"]).sum() / np.abs(st["B"]).sum()),
           "table_max_abs_vs_stored": float(np.abs(B - st["B"]).max()),
           "source_rel_l1_vs_stored": float(np.abs(s - st["s"]).sum() / np.abs(st["s"]).sum()),
           "patches": int(lr.N), "shapes": lr.shape_ids, "finite": bool(np.isfinite(B).all()), "min": float(B.min())}
    save(D / f"table_{C.LR3_PRIMARY}.npz", B=B, s=s)
    rec["table_sha256"] = C.sha(D / f"table_{C.LR3_PRIMARY}.npz")
    C.write(D / "table_manifest.json", rec)
    log("TABLE", rec)


def guides(lr, cam, eval_aux=False, res=RES):
    import lr3_r115 as L3
    sens = L3.sensor(cam, res)
    g4 = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    g8 = lr.guide_pass(cam, res, 8, material=False, scf=True, sens=sens)
    out = {"g4_keys": g4["keys"].to(__import__("torch").int16).cpu().numpy()}
    for k in ("scf", "normal", "depth", "valid_frac", "alb", "alb_std"):
        out[f"g4_{k}"] = g4[k].cpu().numpy()
    for k in ("scf", "normal", "depth", "valid_frac"):
        out[f"g8_{k}"] = g8[k].cpu().numpy()
    aux = None
    if eval_aux:
        ax = lr.guide_pass(cam, res, 8, material=True, scf=False, ids=True, sens=sens)
        aux = {k: v.cpu().numpy() for k, v in ax.items() if k != "keys"}
        import surf_r115 as SF
        aux["overflow_frac_g4"] = np.float64(SF.overflow_fraction(g4["keys"]))
    return out, aux, sens


def data(only):
    D.mkdir(parents=True, exist_ok=True)
    V = VW.load("lr3")
    lr = lr3_runtime()
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("train", "val")]
    if only:
        tags = [t for t in tags if t in only]
    for tag in tags:
        v = V[tag]
        i, cam = v["index"], v["cam"]
        if all((D / f"{tag}_{k}.npz").exists() for k in ("guides", "ladder", "target", "r3")):
            continue
        t0 = time.perf_counter()
        gd, _, sens = guides(lr, cam)
        if not (D / f"{tag}_guides.npz").exists():
            save(D / f"{tag}_guides.npz", **gd)
        if not (D / f"{tag}_ladder.npz").exists():
            lad = np.zeros((12, 2, 9, RES[1], RES[0]), np.float16)
            for lv in range(12):
                for rep in range(2):
                    lad[lv, rep] = lr.frame9(cam, RES, 2 ** lv, C.seed("lr3_ladder", i // 10, (i % 10) * 10 + rep, lv),
                                             b=64, sens=sens).astype(np.float16)
            save(D / f"{tag}_ladder.npz", comps=lad)
        if not (D / f"{tag}_r3.npz").exists():
            r3 = np.zeros((3, 4, 9, RES[1], RES[0]), np.float16)
            for si, spp in enumerate(R3_SPP):
                for rep in range(4):
                    r3[si, rep] = lr.frame9(cam, RES, spp, C.seed("lr3_r3data", i // 10, (i % 10) * 10 + rep, si), b=64,
                                            sens=sens).astype(np.float16)
            save(D / f"{tag}_r3.npz", comps=r3)
        if not (D / f"{tag}_target.npz").exists():
            tg = lr.frame9(cam, RES, 4096, C.seed("lr3_target", i // 10, i % 10, 0), b=64, sens=sens)
            save(D / f"{tag}_target.npz", comp=tg.astype(np.float32))
        lr.ctx and __import__("lr3_r115").dr.flush_malloc_cache()
        log("DATA", tag, round(time.perf_counter() - t0, 1))
    man = {p.name: C.sha(p) for p in sorted(D.glob("L*_*.npz")) if ".tmp" not in p.name}
    C.write(D / "data_manifest.json", {"files": man, "views_sha256": C.sha(VW.PATH_LR3),
                                       "table_sha256": C.sha(D / f"table_{C.LR3_PRIMARY}.npz")})
    log("DATA_COMPLETE", len(man))


def refdir(res):
    return D / ("refs" if tuple(res) == tuple(RES) else f"refs_{res[0]}x{res[1]}")


def refs(only, blocks_from=None, res=RES):
    """Primary resolution: final 32 / dev 16 / hist 16 blocks. Secondary resolutions (512 x 512 shared with the fixture,
    1280 x 720 representative): final views only, 16 blocks (descriptive)."""
    V = VW.load("lr3")
    lr = lr3_runtime()
    prim = tuple(res) == tuple(RES)
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if (v["cls"] in NBLK if prim else v["cls"] == "final")]
    if only:
        tags = [t for t in tags if t in only]
    d = refdir(res)
    d.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        v = V[tag]
        i, cam = v["index"], v["cam"]
        p, pa = d / f"{tag}.npz", d / f"aux_{tag}.npz"
        gd, aux, sens = guides(lr, cam, eval_aux=not pa.exists(), res=res)
        if prim and not (D / f"{tag}_guides.npz").exists():
            save(D / f"{tag}_guides.npz", **gd)
        if aux is not None:
            save(pa, **aux)
        if p.exists() and blocks_from is None:
            continue
        nb = NBLK[v["cls"]] if prim else 16
        t0 = time.perf_counter()
        H, W = res[1], res[0]
        if blocks_from is not None:                 # pre-declared precision escalation: blocks nb0..2 nb0-1 added once
            with np.load(p) as z:
                m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
            nb0 = meta["blocks"]
            assert nb0 == blocks_from
            m15 = np.concatenate([m, m[0:3] + m[3:6], m[0:3] + m[3:6] + m[6:9]], 0)
            s1, s2 = nb0 * m15, nb0 * (var * (nb0 - 1) + m15 * m15)
            rng_b = range(nb0, 2 * nb0)
            os.replace(p, d / f"{tag}_blocks{nb0}.npz")
        else:
            s1, s2, rng_b, meta, nb0 = np.zeros((15, H, W)), np.zeros((15, H, W)), range(nb), None, 0
        seeds = []
        for b in rng_b:
            x = lr.frame9(cam, res, BLOCK_SPP, ref_seed(i, b) + (0 if prim else (600 if res[0] > 1000 else 300)), b=64 if res[0] * res[1] <= 330000 else 16, sens=sens)
            q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)
            s1 += q
            s2 += q * q
            seeds.append(ref_seed(i, b) + (0 if prim else (600 if res[0] > 1000 else 300)))
        n = len(rng_b) + nb0
        mm = s1 / n
        vm = np.maximum(s2 / n - mm * mm, 0.0) * n / (n - 1) / n
        if meta is None:
            meta = {"tag": tag, "blocks": n, "block_spp": BLOCK_SPP, "seeds": seeds, "cam": cam, "res": list(res),
                    "table_sha256": C.sha(D / f"table_{C.LR3_PRIMARY}.npz")}
        else:
            meta.update({"blocks": n, "escalated_from": nb0, "seeds": meta["seeds"] + seeds})
        meta["seconds"] = time.perf_counter() - t0
        tmp = d / f"{tag}.tmp.npz"
        np.savez_compressed(tmp, mean=mm[:9].astype(np.float32), var=vm.astype(np.float32), meta=np.array(json.dumps(meta)))
        os.replace(tmp, p)
        log("REF", tag, n, round(meta["seconds"], 1))
    log("REFS_COMPLETE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("table", "data", "refs"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--blocks-from", type=int)
    ap.add_argument("--res", nargs=2, type=int, default=list(RES))
    a = ap.parse_args()
    if a.step == "table":
        table()
    elif a.step == "data":
        data(a.only)
    else:
        refs(a.only, a.blocks_from, tuple(a.res))
