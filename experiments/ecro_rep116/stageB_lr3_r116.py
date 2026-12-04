"""WL116 Stage B on the LR3 practical scene (development views LD00-LD05 only; TransGI venv, Mitsuba 3.6.4).

LR3 descriptor pass (read-only; the WL115 LR3 adapter's lattice and statements; no random number):
  ok / front    pt114a.Ctx.surface validity (patch found) and camera-facing hit (wi.z > 1e-6), as the native trace
  key           Mitsuba shape registry id (SCF-9 key)
  pid, bin      ECRO storage addresses of the event-1 query (patch of the voxel-cell patching, direction bin toward the camera)
  R1            B[pid, bin(omega_cam)]: the VDEN F_10202 table read at the primary vertex toward the camera (learned events >= 2;
                the coarse model86 representation: one cell per patch, no CAR refinement)
  R1D           the same through a within-object patch derangement of B's rows (common_r116.shape_permutation on POBJ)
  rho           BSDF.eval_diffuse_reflectance at the hit (the WL115 material descriptor: textures evaluated at the hit uv)
  edir          generic BSDF-free direct irradiance: mean over K fixed (deterministic, stratified) emitter samples of
                Mitsuba's sample_emitter_direction weight (radiance / pdf with the visibility test) x max(n . l, 0)
Then the shared diagnostic stageB_r116.diag with the LR3 regions (eval_lr3_r115.lr3_regions) and U_LR3_r0..5 (WL115).

python stageB_lr3_r116.py [--only TAG ...]       then   python stageB_r116.py --aggregate --scene lr3
"""
import argparse
import json
import time

import numpy as np
import torch

import common_r116 as C
import stageB_r116 as B

KLIGHT = 4


def desc_pass_lr3(lr3, cam, res, nsub, tables, sens):
    import lr3_r115 as A
    P, mi, dr, F, U, I32 = A.P, A.mi, A.dr, A.F, A.U, A.I32
    W, H = res
    n = W * H
    m = nsub * nsub
    lane = dr.arange(U, n * m)
    pix = lane % n
    sub = lane // n
    jx = (F(sub % nsub) + 0.5) / nsub
    jy = (F(sub // nsub) + 0.5) / nsub
    pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    ray = mi.Ray3f(ray)
    ctx = lr3.ctx
    si, sid, pid, ok = ctx.surface(ray, mi.Bool(True))
    key = lr3.shape_key(si)
    front = ok & (si.wi.z > 1e-6)
    p = U(dr.maximum(pid, 0))
    bn = ctx.bin_of(*[dr.dot(-ray.d, v) for v in ctx.patch_frame(p)])
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "front": dr.select(front, F(1.), F(0.))}
    for name, B_ in tables.items():
        i3 = (p * P.NB + bn) * 3
        for c in range(3):
            lanes[f"{name}{c}"] = dr.select(front, dr.gather(F, B_, i3 + c, front), 0.)
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    for c, comp in enumerate((a.x, a.y, a.z)):
        lanes[f"rho{c}"] = dr.select(ok, comp, 0.)
    nn = si.n
    E = [F(0.), F(0.), F(0.)]
    for j in range(KLIGHT):
        vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
        u = mi.Point2f((F(sub) + (j + 0.5) / KLIGHT) / m, vv - dr.floor(vv))
        ds, ew = lr3.scene.sample_emitter_direction(si, u, True, ok)
        cosv = dr.maximum(dr.dot(nn, ds.d), 0.)
        on = ok & (ds.pdf > 0)
        for c, ch in enumerate((ew.x, ew.y, ew.z)):
            E[c] = E[c] + dr.select(on, ch * cosv, 0.) * (1.0 / KLIGHT)
    for c in range(3):
        lanes[f"edir{c}"] = E[c]
    ints = {"key": dr.select(ok, key, I32(-1)), "pid": dr.select(ok, pid, I32(-1)), "bin": dr.select(ok, I32(bn), I32(-1))}
    names = sorted(lanes)
    dr.eval([lanes[k] for k in names], [ints[k] for k in sorted(ints)])
    dr.sync_thread()
    out = {k: lanes[k].torch().view(m, H, W).float() for k in names}
    for k, v in ints.items():
        out[k] = v.torch().view(m, H, W).long().masked_fill(out["ok"] <= 0, -1)
    return out


def rgb(d, name):
    return torch.stack([d[f"{name}{c}"] for c in range(3)], 1)


def prep_lr3(tag, V, lr3, tabs):
    import lr3_r115 as A
    import eval_lr3_r115 as EL
    import data_lr3_r115 as DL
    v = V[tag]
    t0 = time.perf_counter()
    res = C.C5.LR3_RES
    cam = v["cam"]
    sens = A.sensor(cam, res)
    rd = DL.refdir(res)
    with np.load(rd / f"{tag}.npz") as z:
        ref_mean, meta = z["mean"].astype(np.float64), json.loads(str(z["meta"]))
    assert meta["cam"] == cam and list(meta["res"]) == list(res), "reference camera / resolution identity"
    with np.load(rd / f"aux_{tag}.npz") as z:
        aux = {k: z[k] for k in z.files}
    dev = "cuda"
    Tm = torch.as_tensor(ref_mean, dtype=torch.float32, device=dev)
    Tc = {"e1": Tm[0:3], "low": Tm[0:3] + Tm[3:6], "high": Tm[6:9], "e2h": Tm[3:6] + Tm[6:9], "total": Tm[0:3] + Tm[3:6] + Tm[6:9]}
    hist, cls = EL.lr3_regions(aux, Tc["low"].cpu().numpy())
    clsm = {k: torch.as_tensor(m_, device=dev) for k, m_ in cls.items()}
    g4 = lr3.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    dsc = desc_pass_lr3(lr3, cam, res, 4, tabs, sens)
    front, okw = dsc["front"], dsc["ok"]
    rho_l = B.lum(rgb(dsc, "rho"))
    X = {"R1": (B.lum(rgb(dsc, "R1")), front), "R1D": (B.lum(rgb(dsc, "R1D")), front),
         "R1rho": (B.lum(rgb(dsc, "R1")) / rho_l.clamp(min=1e-4), front), "edir": (B.lum(rgb(dsc, "edir")), okw),
         "rho": (rho_l, okw)}
    S = {}
    for k, (z, w) in X.items():
        pos = z[w > 0]
        eps = 1e-3 * float(pos[pos > 0].median()) if (pos > 0).any() else 1e-6
        S[k] = B.stats_log(z, w, eps)
    vfr = okw.mean(0)
    keys = dsc["key"]
    ukeys = [int(k) for k in torch.unique(keys) if int(k) >= 0]
    cov = torch.stack([(keys == k).float().mean(0) for k in ukeys])
    c0 = 2 * 4 + 2
    lowh = []
    for r in range(B.REPS):
        s = C.seed("stageB", 2 + v["index"] // 100, v["index"] % 100, r)
        comps = torch.as_tensor(lr3.frame9(cam, res, B.SPP, s, sens=sens), dtype=torch.float32, device=dev)
        lowh.append((comps[0:3] + comps[3:6], comps[6:9]))
    return {"tag": tag, "state": "LR3_static", "index": v["index"], "Tc": Tc, "clsm": clsm, "S": S, "vfr": vfr, "cov": cov,
            "nrm": g4["normal"], "dep": g4["depth"], "cell_c": dsc["pid"][c0], "bin_c": dsc["bin"][c0], "lowh": lowh,
            "g4": g4, "valid": torch.as_tensor(aux["valid_frac"] > 0, device=dev), "t0": t0}


def main(only):
    import lr3_r115 as A
    import recon_r115 as RU
    import views_r115 as VW
    out_dir = C.OUT / "stageB"
    out_dir.mkdir(parents=True, exist_ok=True)
    V = VW.load("lr3")
    lr3 = A.LR3(C.C5.LR3_XML)
    with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
        Bt = np.ascontiguousarray(z["B"], np.float32)
    perm = C.shape_permutation(np.asarray(lr3.ctx.G.POBJ), C.CORRUPT_SEED)
    lr3.set_table(Bt)
    tabs = {"R1": A.P.fl(Bt), "R1D": A.P.fl(np.ascontiguousarray(Bt[perm]))}
    models = {f"UL_r{k}": RU.load_am(C.MODELS115 / f"U_LR3_r{k}.pt") for k in range(6)}
    for tag in C.DEV_LR3:
        if only and tag not in only:
            continue
        if (out_dir / f"lr3_{tag}.json").exists():
            continue
        B.diag("lr3", prep_lr3(tag, V, lr3, tabs), models, out_dir)
        A.dr.flush_malloc_cache()
    B.log("STAGEB_LR3_COMPLETE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(a.only)


def guide_pass_x(lr3, cam, res, nsub, xnames, table=None, sens=None, fused=True):
    """Online acquisition on LR3: lr3_r115.LR3.guide_pass statements (material, SCF-9) + the TCK descriptor from the same primary
    hits (R1 / R1D: the patch query and one table gather per sub-sample, the pt114a.Ctx.surface validity / facing rule; edir: KLIGHT
    emitter samples). Checked against guide_pass + desc_pass_lr3 (guides bitwise, field bitwise)."""
    import lr3_r115 as A
    import recon_r116 as R6
    import surf_r115 as SF
    P, mi, dr, F, U, I32 = A.P, A.mi, A.dr, A.F, A.U, A.I32
    W, H = res
    sens = sens or A.sensor(cam, res)
    n = W * H
    m = nsub * nsub
    lane = dr.arange(U, n * m)
    pix = lane % n
    sub = lane // n
    jx = (F(sub % nsub) + 0.5) / nsub
    jy = (F(sub // nsub) + 0.5) / nsub
    pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    ray = mi.Ray3f(ray)
    si = lr3.scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    key = lr3.shape_key(si)
    d = ray.d
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f"n{q}"] = dr.select(ok, comp, 0.)
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    for c, comp in enumerate((a.x, a.y, a.z)):
        lanes[f"a{c}"] = dr.select(ok, comp, 0.)
    ctx = lr3.ctx
    if xnames:                                  # pt114a.Ctx.surface rule on the same hit: patch record, facing flip
        sid = ctx.shape_id(si)
        pid, front = ctx.patch_of(si, sid, -d)
        okp = ok & (pid >= 0)
        si.n = dr.select(front, si.n, -si.n)
        si.sh_frame = mi.Frame3f(dr.select(front, si.sh_frame.n, -si.sh_frame.n))
        si.wi = si.to_local(-d)
    if any(x in ("R1", "R1D") for x in xnames):
        fr = okp & (si.wi.z > 1e-6)
        p = U(dr.maximum(pid, 0))
        bn = ctx.bin_of(*[dr.dot(-d, v) for v in ctx.patch_frame(p)])
        i3 = (p * P.NB + bn) * 3
        lanes["rw"] = dr.select(fr, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(fr, dr.gather(F, table, i3 + c, fr), 0.)
    if "edir" in xnames:
        E = [F(0.), F(0.), F(0.)]
        for j in range(KLIGHT):
            vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
            u = mi.Point2f((F(sub) + (j + 0.5) / KLIGHT) / m, vv - dr.floor(vv))
            ds, ew = lr3.scene.sample_emitter_direction(si, u, True, okp)
            cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
            on = okp & (ds.pdf > 0)
            for c, ch in enumerate((ew.x, ew.y, ew.z)):
                E[c] = E[c] + dr.select(on, ch * cosv, 0.) * (1.0 / KLIGHT)
        lanes["ew"] = dr.select(okp, F(1.), F(0.))
        for c in range(3):
            lanes[f"e{c}"] = E[c]
    names = sorted(lanes)
    dr.eval([lanes[k] for k in names], key)
    dr.sync_thread()
    L = {k: lanes[k].torch().view(m, H, W) for k in names}
    keys = key.torch().view(m, H, W).to(torch.int32).contiguous()
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"keys": keys, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    g["scf"] = SF.scf(keys, fused=fused)
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        fl = []
        for x in xnames:
            if x == "edir":
                fl.append(R6.field(torch.stack([L[f"e{c}"] for c in range(3)], 1), L["ew"], C.LUMA))
            else:
                fl.append(R6.field(torch.stack([L[f"r{c}"] for c in range(3)], 1), L["rw"], C.LUMA))
        g["x"] = R6.stack_fields(fl)
    return g
