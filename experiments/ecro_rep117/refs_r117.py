"""WL117 T_ECRO_current references and the reference-identity check (current runtime; candidate-independent; before evidence).

--scene lr3    final116 LG00-LG11 at 640 x 360: 64 blocks x 4,096 spp of the CURRENT native frame (launches of 64 spp, launch seeds
               lr3_r115.launch_seed of the block seed), WL116's 15-plane accumulation (refs_r116.accumulate); block seeds from the
               WL117 'ref' family (5 + j // 10, j % 10, b). The current LR3 native frame is not sample-identical to the historical stack
               (Mitsuba 3.6.4 -> 3.9.1: texture-evaluation differences, mean relative frame difference 3-5e-4 at equal seeds), so its
               expectation is re-established here. Aux planes (geometry ids, ROI support) are WL116's (camera identity re-checked in eval).
               -> OUT/lr3/refs/<TAG>.npz
--scene sss    reference identity check for reusing WL116's T_ECRO references on the current runtime (same-seed frames agree to
               2-6e-7 mean relative): Y00, Y05, Y10 x 8 blocks x 8,192 spp of the current frame (WL117 seeds), compared per pixel with
               the WL116 reference (z of the difference against both variances, global relative difference of the mean against its SE).
--check lr3    the same identity statistics between the new LR3 references and WL116's (quantifies the stack shift).
-> OUT/refs_check_<scene>.json
--scene sss --regen   (frozen fallback, only if the SSS reuse rule fails) sealed116 + edited views: 32 blocks x 8,192 spp of the
               current frame, block seeds ('ref', 1, view position, b) -> OUT/refs/CAR1/<TAG>.npz
--extend TAG ...      (frozen precision escalation, once per view) adds as many independent blocks again (SSS 32, LR3 64; next block
               numbers, same seed rule) and combines them with the existing file (pooled block variance); the original is kept as
               <TAG>.base.npz
"""
import argparse
import json
import os
import time

import numpy as np

import common_r117 as C


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def accumulate(render, blocks):
    s1 = s2 = None
    seeds = []
    for b, sd in blocks:
        x = render(sd)
        q = np.concatenate([x, x[0:3] + x[3:6], x[0:3] + x[3:6] + x[6:9]], 0)
        s1 = q if s1 is None else s1 + q
        s2 = q * q if s2 is None else s2 + q * q
        seeds.append(sd)
    n = len(blocks)
    mm = s1 / n
    vm = np.maximum(s2 / n - mm * mm, 0.0) * n / (n - 1) / n
    return mm, vm, seeds, n


def identity(m_cur, v_cur, m_ref, v_ref, LUMA):
    """per-pixel z of the TOTAL luminance difference against both variances of the mean; global mean difference vs its SE."""
    lum = lambda x: np.tensordot(LUMA, x[12:15] if x.shape[0] == 15 else x[0:3] + x[3:6] + x[6:9], 1)
    lv = lambda v: np.tensordot(np.asarray(LUMA) ** 2, v[12:15], 1)
    a, b = lum(m_cur), lum(m_ref)
    va, vb = lv(v_cur), lv(v_ref)
    ok = (va + vb) > 0
    z = (a - b)[ok] / np.sqrt((va + vb)[ok])
    gd = float(a.sum() - b.sum())
    gse = float(np.sqrt(va.sum() + vb.sum()))
    return {"z2_mean": float(np.mean(z * z)), "frac_abs_z_gt3": float(np.mean(np.abs(z) > 3)), "pixels": int(ok.sum()),
            "global_rel_diff": gd / float(b.sum()), "global_diff_over_se": gd / gse if gse > 0 else None}


def combine(p, mm2, vm2, seeds2, n2, extra_meta):
    """pool an existing reference file (n1 blocks) with n2 new blocks (means mm2, variance of the mean vm2) -> overwrite p, keep base."""
    with np.load(p) as z:
        m1, v1, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
    n1 = meta["blocks"]
    m1 = np.concatenate([m1, m1[0:3] + m1[3:6], m1[0:3] + m1[3:6] + m1[6:9]], 0)
    s1, s2 = v1 * n1, vm2 * n2                                # per-block variances
    n = n1 + n2
    mm = (n1 * m1 + n2 * mm2) / n
    sig = ((n1 - 1) * s1 + (n2 - 1) * s2 + (n1 * n2 / n) * (m1 - mm2) ** 2) / (n - 1)
    vm = sig / n
    os.replace(p, p.with_name(p.stem + ".base.npz"))
    meta.update(extra_meta)
    meta.update({"blocks": n, "escalated_from": n1, "seeds": list(meta["seeds"]) + list(seeds2)})
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, mean=mm[:9].astype(np.float32), var=vm.astype(np.float32), meta=np.array(json.dumps(meta)))
    os.replace(tmp, p)


def lr3_refs(only, extend=False):
    import rtlr3_r117 as L3
    import views_r116 as VW
    import torch
    V = VW.load("lr3")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "final116"]
    pos = {t: j for j, t in enumerate(tags)}
    res = (640, 360)
    rt = L3.Runtime(res)
    d = C.OUT / "lr3" / "refs"
    d.mkdir(parents=True, exist_ok=True)
    tsha = C.hashlib.sha256(rt.lr.B.detach().cpu().numpy().tobytes()).hexdigest()
    for tag in tags:
        if only and tag not in only:
            continue
        p = d / f"{tag}.npz"
        if p.exists() != extend or (extend and p.with_name(p.stem + ".base.npz").exists()):
            continue
        cam = V[tag]["cam"]
        j = pos[tag]
        t0 = time.perf_counter()

        def render(sd):
            acc = None
            for launch in range(4096 // 64):
                x = rt.frame(cam, 64, C.launch_seed_splitmix(sd, launch)).double()
                acc = x if acc is None else acc + x
            return (acc / (4096 // 64)).cpu().numpy()
        b0 = 64 if extend else 0
        blocks = [(b, C.seed("ref", 5 + j // 10, j % 10, b)) for b in range(b0, b0 + 64)]
        mm, vm, seeds, n = accumulate(render, blocks)
        if extend:
            combine(p, mm, vm, seeds, n, {"seconds_extension": time.perf_counter() - t0})
            log("EXTENDED", tag, n)
            continue
        meta = {"tag": tag, "blocks": n, "block_spp": 4096, "launch_spp": 64, "seeds": seeds, "cam": cam, "res": list(res),
                "runtime": "current (Main WL117 shared runtime, Mitsuba 3.9.1 / Dr.Jit 1.5.0)", "table_sha256": tsha,
                "aux": "WL116 lr3/refs/aux_<TAG>.npz (reused; camera identity re-checked by eval_r117)", "seconds": time.perf_counter() - t0}
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, mean=mm[:9].astype(np.float32), var=vm.astype(np.float32), meta=np.array(json.dumps(meta)))
        os.replace(tmp, p)
        torch.cuda.empty_cache()
        log("REF", tag, n, round(meta["seconds"], 1))


def check_lr3():
    import views_r116 as VW
    V = VW.load("lr3")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "final116"]
    out = {}
    for tag in tags:
        with np.load(C.OUT / "lr3" / "refs" / f"{tag}.npz") as z:
            mc, vc = z["mean"].astype(np.float64), z["var"].astype(np.float64)
        with np.load(C.C6A.OUT116 / "lr3" / "refs" / f"{tag}.npz") as z:
            mh, vh = z["mean"].astype(np.float64), z["var"].astype(np.float64)
        out[tag] = identity(np.concatenate([mc, mc[0:3] + mc[3:6], mc[0:3] + mc[3:6] + mc[6:9]]), vc,
                            np.concatenate([mh, mh[0:3] + mh[3:6], mh[0:3] + mh[3:6] + mh[6:9]]), vh, C.C6A.LUMA)
        log("CHECK", tag, out[tag])
    return out


def sss_regen(only, extend=False):
    """frozen fallback: current-runtime T_ECRO for sealed116 + edited views (32 blocks x 8,192 spp; escalation +32 blocks)."""
    import rtsss_r117 as S
    import views_r116 as VW
    V = VW.load("sss")
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("sealed116", "edited")]
    d = C.OUT / "refs" / "CAR1"
    d.mkdir(parents=True, exist_ok=True)
    rt = S.Runtime("CAR1")
    cur = None
    for j, tag in enumerate(tags):
        if only and tag not in only:
            continue
        p = d / f"{tag}.npz"
        if p.exists() != extend or (extend and p.with_name(p.stem + ".base.npz").exists()):
            continue
        v = V[tag]
        if cur != v["state"]:
            rt.set_state(v["g"], v["l"])
            cur = v["state"]

        def render(sd):
            acc = None
            for launch in range(8192 // 64):
                x = rt.frame(v["cam"], 64, C.launch_seed_splitmix(sd, launch)).double()
                acc = x if acc is None else acc + x
            return (acc / (8192 // 64)).cpu().numpy()
        t0 = time.perf_counter()
        b0 = 32 if extend else 0
        mm, vm, seeds, n = accumulate(render, [(b, C.seed("ref", 1, j, b)) for b in range(b0, b0 + 32)])
        if extend:
            combine(p, mm, vm, seeds, n, {"seconds_extension": time.perf_counter() - t0})
            log("EXTENDED", tag, n)
            continue
        meta = {"tag": tag, "car": "CAR1", "blocks": n, "block_spp": 8192, "launch_spp": 64, "seeds": seeds, "cam": v["cam"], "state": v["state"],
                "runtime": "current (Main WL117 shared runtime, Mitsuba 3.9.1 / Dr.Jit 1.5.0)", "seconds": time.perf_counter() - t0}
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, mean=mm[:9].astype(np.float32), var=vm.astype(np.float32), meta=np.array(json.dumps(meta)))
        os.replace(tmp, p)
        log("REF", tag, n, round(meta["seconds"], 1))


def check_sss():
    import rtsss_r117 as S
    import views_r116 as VW
    V = VW.load("sss")
    rt = S.Runtime("CAR1")
    out = {}
    cur = None
    for j, tag in enumerate(("Y00", "Y05", "Y10")):
        v = V[tag]
        if cur != v["state"]:
            rt.set_state(v["g"], v["l"])
            cur = v["state"]

        def render(sd):
            acc = None
            for launch in range(8192 // 64):
                x = rt.frame(v["cam"], 64, C.launch_seed_splitmix(sd, launch)).double()
                acc = x if acc is None else acc + x
            return (acc / (8192 // 64)).cpu().numpy()
        t0 = time.perf_counter()
        mm, vm, seeds, n = accumulate(render, [(b, C.seed("ref", 0, j, b)) for b in range(8)])
        with np.load(C.C6A.OUT116 / "refs" / "CAR1" / f"{tag}.npz") as z:
            mh, vh, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == v["cam"] and meta["state"] == v["state"]
        r = identity(mm, vm, np.concatenate([mh, mh[0:3] + mh[3:6], mh[0:3] + mh[3:6] + mh[6:9]]), vh, C.C6A.LUMA)
        r.update({"blocks_current": n, "block_spp": 8192, "ref_blocks": meta["blocks"], "seconds": time.perf_counter() - t0})
        out[tag] = r
        log("CHECK", tag, r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--extend", nargs="*")
    a = ap.parse_args()
    if a.extend:
        (lr3_refs if a.scene == "lr3" else sss_regen)(a.extend, extend=True)
    elif a.scene == "lr3" and not a.check:
        lr3_refs(a.only)
    elif a.scene == "sss" and a.regen:
        sss_regen(a.only)
    else:
        res = check_sss() if a.scene == "sss" else check_lr3()
        (C.OUT / f"refs_check_{a.scene}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("REFS117_DONE", a.scene, a.check)
    os._exit(0)
