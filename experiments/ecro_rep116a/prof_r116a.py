"""WL116A Stage A: baseline recovery and online cost attribution of the WL116 arms (U / G / T / D) on the Main RTX 5080.

auth   --scene sss|lr3
    * WL116 protocol sha256 (frozen a6d8b441) and every checkpoint's sha256 against its WL116 training log (T / G / D x 6 per
      scene) and the WL115 U files;
    * replay of sealed decision items (SSS sealed116 Y00 spp 4, LR3 final116 LG01 spp 4; replicates 0-1): frames, guides,
      descriptor fields and all 24 reconstructions (U / G / T / D x 6) recomputed from the frozen inputs, per-replicate ROI
      metrics compared with WL116's stored eval item (bitwise floats). This authenticates checkpoints, transport state, camera,
      descriptor acquisition, guides, observations and the historical operator in one test.
stages --scene sss|lr3 [--res WxH ...] [--rounds N] [--attrib-rounds M]
    Camera-changing workload (camera alternates every call, WL116 cameras: SSS F0_V0 / F0_H1 on F0 with CAR1, LR3 LD00 / LD01),
    the U_r0 / G_r0 / T_r0 checkpoints (cost does not depend on the realization; D = T's cost: same acquisition, another table).
    (1) wall: synchronized wall-clock of the WL116 statements (uninstrumented functions), interleaved shuffled rounds;
        components guides_U / guides_R1 / guides_G / guides_T, recon_U / recon_G / recon_T (WL116 CUDA graphs), sub_* (guide pass
        + graph), native frames 1 / 4 / 8 spp; plus recon_Gx / recon_Tx (WL116A exact-execution graphs, recon_r116a.GraphX)
        for the Stage B comparison.
    (2) attribution: instrumented copies of the guide pass and of the eager reconstruction (identical statements with phase
        marks; outputs checked bitwise against the uninstrumented functions). Per phase: host wall (perf_counter), torch device
        span (CUDA events), Dr.Jit device time (kernel history: every Dr.Jit / OptiX kernel's execution time); NVTX ranges
        'A:<component>/<phase>' for the nsys run (nsys_r116a.py attributes every device kernel to its innermost range).
    (3) memory: peak torch allocation per component, persistent buffers of the graphs.
-> OUT/stageA/auth_<scene>.json, OUT/stageA/stages_<scene>.json
"""
import argparse
import json
import random
import time
from contextlib import contextmanager

import numpy as np
import torch

import common_r116a as C
import recon_r111 as RC
import recon_r115 as RU
import recon_r116 as R6
import timing_r114 as T4

log = T4.log
NV = torch.cuda.nvtx


class _LazyRX:
    """recon_r116a (WL116A exact-execution operator, Stage B) imported on first use: Stage A measures the WL116 statements
    only and does not depend on it."""

    def __getattr__(self, k):
        import recon_r116a
        return getattr(recon_r116a, k)


RX = _LazyRX()


# ------------------------------------------------------------------------------------------------ phase recorder
class Phases:
    """Host wall / torch device span per phase of one instrumented call, with NVTX ranges."""

    def __init__(self, comp, nvtx=True):
        self.comp, self.nvtx = comp, nvtx
        self.host, self.ev = {}, {}
        self._cur = None

    def start(self, name):
        if self._cur is not None:
            self.stop()
        if self.nvtx:
            NV.range_push(f"A:{self.comp}/{name}")
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        self._cur = (name, time.perf_counter(), e0)

    def stop(self):
        name, t0, e0 = self._cur
        e1 = torch.cuda.Event(enable_timing=True)
        e1.record()
        self.host[name] = self.host.get(name, 0.0) + 1000.0 * (time.perf_counter() - t0)
        self.ev.setdefault(name, []).append((e0, e1))
        if self.nvtx:
            NV.range_pop()
        self._cur = None

    def device(self):
        torch.cuda.synchronize()
        return {k: float(sum(a.elapsed_time(b) for a, b in v)) for k, v in self.ev.items()}


@contextmanager
def nvtx(name):
    NV.range_push(name)
    try:
        yield
    finally:
        NV.range_pop()


def same(a, b):
    if isinstance(a, dict):
        return all(same(a[k], b[k]) for k in a)
    return bool(torch.equal(a, b))


# ------------------------------------------------------------------------------------------------ instrumented reconstruction
@torch.no_grad()
def recon_inst(kind, net, low, high, spp, g, xd, P):
    """kind 'U' (run_u statements), 'T' (run_t statements, historical operator), 'X' (run_x: exact-execution operator)."""
    r = torch.nn.functional.relu
    Fn = torch.nn.functional
    P.start("features")
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(spp), device=low.device)
    d = RU.desc_m(g["alb"][None], g["alb_std"][None, None])
    if kind == "U":
        x = RU.features_u(low[None], high[None], g["scf"][None], g["normal"][None], g["depth"][None, None], ess, d)
    else:
        x = R6.features_t(low[None], high[None], g["scf"][None], g["normal"][None], g["depth"][None, None], ess, d, xd["feat"][None])
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16):
        P.start("stem")
        if kind == "U":
            s0 = r(net.stem(x))
        else:
            s0 = r(net.stem(x[:, :R6.RP.CIN]) + net.stem_x(x[:, R6.RP.CIN:]))
        P.start("trunk")
        s1 = r(net.e1(r(net.d1(s0))))
        s2 = r(net.e2(r(net.d2(s1))))
        s3 = r(net.e3(r(net.d3(s2))))
        u = Fn.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u = r(net.u2(torch.cat([u, s2], 1)))
        u = Fn.interpolate(u, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u = r(net.u1(torch.cat([u, s1], 1)))
        u = Fn.interpolate(u, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        f = r(net.fuse(torch.cat([u, s0], 1)))
        if kind == "U":
            P.start("head")
            _, Cf, H_, W_ = f.shape                     # CompactNet.forward inference GEMM head (NCHW logits)
            fm = f.permute(0, 2, 3, 1).reshape(H_ * W_, Cf)
            wt = net.head.weight.view(RC.HEAD, Cf)
            logits = torch.addmm(net.head.bias[:, None].to(fm.dtype), wt.to(fm.dtype), fm.t()).view(1, RC.HEAD, H_, W_)
        else:
            P.start("beta")
            beta = Fn.softplus(net.head_b(f).float())
            P.start("head")
            logits = net.head(f)
    if kind == "U":
        P.start("filter")
        lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), logits)
    elif kind == "T":
        mu, sig, val = xd["mu"][None].float(), xd["sig"][None].float(), xd["valid"][None].float()
        P.start("mod_convert")
        B = 1
        v = logits.float().contiguous().view(B, len(R6.DIL), RC.NCOMP, 25, H, W)
        out = []
        for p, dd in enumerate(R6.DIL):
            acc = v[:, p]
            for rr in range(mu.shape[1]):
                P.start("mod_relation")
                la = R6.relation(mu[:, rr:rr + 1], sig[:, rr:rr + 1], val[:, rr:rr + 1], dd)
                P.start("mod_accumulate")
                b = beta.float()[:, R6.NBETA * rr + RC.NCOMP * p:R6.NBETA * rr + RC.NCOMP * (p + 1)]
                acc = acc + b[:, :, None] * la[:, None]
            out.append(acc)
        P.start("mod_stack")
        lg = torch.stack(out, 1).view(B, len(R6.DIL) * RC.NCOMP * 25, H, W)
        P.start("filter")
        lo, hi = RC.spatial_fused(low[None].float(), high[None].float(), lg)
    else:
        P.start("filter_tck")
        lo, hi = RX.tck_fused(low[None].float(), high[None].float(), logits, beta.float(), xd["mu"][None].float(),
                              xd["sig"][None].float(), xd["valid"][None].float())
    P.stop()
    return lo[0], hi[0]


# ------------------------------------------------------------------------------------------------ instrumented guide passes
def gp_sss(ctx, cam, nsub, xnames, rep, lights, P, fused=True):
    """desc_r116.Ctx116X.guide_pass_x statements (xnames () = the U guide pass) with phase marks."""
    import desc_r116 as D
    import surf_r115 as SF
    mi, dr, F, U = D.mi, D.dr, D.F, D.U
    RES = D.RES
    P.start("trace")
    ray, m = ctx.lattice_rays(cam, nsub)
    d = ray.d
    si = ctx.scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    sid = dr.select(ok, U(ctx.shape_id(si)), U(15))
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f"n{q}"] = dr.select(ok, comp, 0.)
    pid, bn = ctx.patch_bin(si, dr.minimum(sid, U(8)), -d)
    mid = dr.gather(U, ctx.PMATU, pid, ok)
    for c in range(3):
        lanes[f"a{c}"] = dr.select(ok, dr.gather(F, ctx.ALBF, mid * 3 + c, ok), 0.)
    if any(x in ("R1", "R1D") for x in xnames):
        wi = si.to_local(-d)
        front = ok & (wi.z > 1e-6)
        a, b = ctx.subcoord(si, pid)
        v = ctx.lookup(rep, {"pid": pid, "bin": bn, "a": a, "b": b, "w": mi.Vector3f(-d), "act": front})
        lanes["rw"] = dr.select(front, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(front, v[c], 0.)
    if "edir" in xnames:
        E = [F(0.), F(0.), F(0.)]
        for l_ in range(lights.n):
            dl = lights.pos[l_] - si.p
            d2 = dr.squared_norm(dl)
            wl = dl / dr.maximum(dr.sqrt(d2), 1e-12)
            cosv = dr.dot(nn, wl)
            on = ok & (cosv > 1e-6) & (dr.dot(-wl, lights.axis[l_]) > lights.cc[l_])
            sray, sing = ctx.spawn_to(si, lights.pos[l_])
            on = on & ~sing
            vis = on & ~ctx.scene.ray_test(sray, on)
            g_ = dr.select(vis, cosv / dr.maximum(d2, 1e-12), 0.)
            for c, ch in enumerate((lights.rgb[l_].x, lights.rgb[l_].y, lights.rgb[l_].z)):
                E[c] = E[c] + g_ * ch
        for c in range(3):
            lanes[f"e{c}"] = E[c]
    keys_ = sorted(lanes)
    P.start("eval")
    dr.eval([lanes[k] for k in keys_], sid)
    P.start("sync")
    dr.sync_thread()
    P.start("wrap")
    L = {k: lanes[k].torch().view(m, RES, RES) for k in keys_}
    sidt = sid.torch().view(m, RES, RES)
    P.start("geom")
    okb = L["ok"] > 0
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    keys = torch.where(okb, sidt.to(torch.int32), torch.full_like(sidt, -1, dtype=torch.int32)).contiguous()
    g["keys"] = keys
    P.start("scf")
    g["scf"] = SF.scf(keys, fused=fused)
    P.start("material")
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        fl = []
        for x in xnames:
            P.start(f"field_{x}")
            if x == "edir":
                fl.append(R6.field(torch.stack([L[f"e{c}"] for c in range(3)], 1), L["ok"], C.LUMA))
            else:
                fl.append(R6.field(torch.stack([L[f"r{c}"] for c in range(3)], 1), L["rw"], C.LUMA))
        P.start("stack")
        g["x"] = R6.stack_fields(fl)
    P.stop()
    return g


def gp_lr3(lr3, cam, res, nsub, xnames, table, sens, P, fused=True):
    """stageB_lr3_r116.guide_pass_x statements (xnames () = lr3_r115.LR3.guide_pass(material, scf)) with phase marks."""
    import lr3_r115 as A
    import surf_r115 as SF
    import stageB_lr3_r116 as BL
    Pm, mi, dr, F, U = A.P, A.mi, A.dr, A.F, A.U
    W, H = res
    P.start("trace")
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
    if xnames:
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
        i3 = (p * Pm.NB + bn) * 3
        lanes["rw"] = dr.select(fr, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(fr, dr.gather(F, table, i3 + c, fr), 0.)
    if "edir" in xnames:
        E = [F(0.), F(0.), F(0.)]
        for j in range(BL.KLIGHT):
            vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
            u = mi.Point2f((F(sub) + (j + 0.5) / BL.KLIGHT) / m, vv - dr.floor(vv))
            ds, ew = lr3.scene.sample_emitter_direction(si, u, True, okp)
            cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
            on = okp & (ds.pdf > 0)
            for c, ch in enumerate((ew.x, ew.y, ew.z)):
                E[c] = E[c] + dr.select(on, ch * cosv, 0.) * (1.0 / BL.KLIGHT)
        lanes["ew"] = dr.select(okp, F(1.), F(0.))
        for c in range(3):
            lanes[f"e{c}"] = E[c]
    names = sorted(lanes)
    P.start("eval")
    dr.eval([lanes[k] for k in names], key)
    P.start("sync")
    dr.sync_thread()
    P.start("wrap")
    L = {k: lanes[k].torch().view(m, H, W) for k in names}
    keys = key.torch().view(m, H, W).to(torch.int32).contiguous()
    P.start("geom")
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"keys": keys, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    P.start("scf")
    g["scf"] = SF.scf(keys, fused=fused)
    P.start("material")
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        fl = []
        for x in xnames:
            P.start(f"field_{x}")
            if x == "edir":
                fl.append(R6.field(torch.stack([L[f"e{c}"] for c in range(3)], 1), L["ew"], C.LUMA))
            else:
                fl.append(R6.field(torch.stack([L[f"r{c}"] for c in range(3)], 1), L["rw"], C.LUMA))
        P.start("stack")
        g["x"] = R6.stack_fields(fl)
    P.stop()
    return g


# ------------------------------------------------------------------------------------------------ timing helpers
def timed(fn):
    def run():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return 1000.0 * (time.perf_counter() - t0)
    return run


def interleaved(fns, rounds, warm, rng, flip):
    for _ in range(warm):
        for f in fns.values():
            flip()
            f()
    out = {k: [] for k in fns}
    for _ in range(rounds):
        order = list(fns)
        rng.shuffle(order)
        for k in order:
            flip()
            out[k].append(fns[k]())
    return out


def summ(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max()), "n": int(v.size)}


def graph_device_ms(run, n):
    """median device time of a CUDA-graph replay (one enqueue: the event span is the device execution)."""
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        run()
        e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1))
    return summ(out)


class DrHist:
    def __init__(self, dr):
        self.dr = dr

    def __enter__(self):
        self.dr.kernel_history()                         # clear
        self.dr.set_flag(self.dr.JitFlag.KernelHistory, True)
        return self

    def __exit__(self, *a):
        self.dr.set_flag(self.dr.JitFlag.KernelHistory, False)

    def take(self):
        h = self.dr.kernel_history()
        rec = []
        for e in h:
            rec.append({"type": str(e.get("type")), "size": int(e.get("size", 0)), "exec_ms": float(e.get("execution_time", 0.0)),
                        "codegen_ms": float(e.get("codegen_time", 0.0)), "backend_ms": float(e.get("backend_time", 0.0)),
                        "cache_hit": bool(e.get("cache_hit", False)), "ops": int(e.get("operation_count", 0)),
                        "hash": str(e.get("hash", ""))})
        return rec


def save_inputs(name, low, high, gU, gG, gT):
    """reconstruction inputs of the attribution workload (for the renderer-free Nsight Compute run, ncu_r116a.py)."""
    d = C.OUT / "stageA" / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    cpu = lambda g: {k: (cpu(v) if isinstance(v, dict) else v.detach().cpu()) for k, v in g.items()}
    torch.save({"low": low.cpu(), "high": high.cpu(), "gU": cpu(gU), "gG": cpu(gG), "gT": cpu(gT)}, d / f"{name}.pt")


# ------------------------------------------------------------------------------------------------ scenes
class SceneSSS:
    """WL116 SSS timing workload: F0 (CAR1 regenerated), cameras F0_V0 / F0_H1, 512 x 512, the fixture's point lights."""
    name = "sss"

    def __init__(self):
        import core113 as K
        import desc_r116 as D
        import rt_r115 as R
        V = {v["key"]: v for v in K.views().values()}
        self.v0 = V["F0"]
        self.cams = (dict(K.views()["F0_V0"]["cam"]), dict(K.views()["F0_H1"]["cam"]))
        self.R, self.K = R, K
        self.cs = R.CarState("CAR1")
        t0 = time.perf_counter()
        self.tb, _ = self.cs.regenerate(self.v0["g"], self.v0["l"])
        R.sync()
        self.regen_first_ms = 1000.0 * (time.perf_counter() - t0)
        self.ctx = D.Ctx116X(self.v0["g"])
        self.tbD = K.corrupt_car(self.tb, np.asarray(self.ctx.G.PSID), C.C6.CORRUPT_SEED)
        self.L = K.PT.Lights(self.v0["l"])
        self.dr = D.dr
        self.info = {"nlights": int(self.L.n), "regen_first_ms": self.regen_first_ms}

    def set_res(self, res):
        assert tuple(res) == (512, 512)

    def guides(self, kind, c):
        ctx, cam, L = self.ctx, self.cams[c], self.L
        if kind == "U":
            return ctx.guide_pass_u(cam, 4, material=True, scf=True, fused=True)
        xn = {"R1": ("R1",), "G": ("edir",), "T": ("edir", "R1"), "D": ("edir", "R1")}[kind]
        rep = self.tbD["rep"] if kind == "D" else self.tb["rep"]
        return ctx.guide_pass_x(cam, 4, xn, rep=rep, lights=L)

    def guides_inst(self, kind, c, P):
        xn = {"U": (), "R1": ("R1",), "G": ("edir",), "T": ("edir", "R1")}[kind]
        return gp_sss(self.ctx, self.cams[c], 4, xn, self.tb["rep"], self.L, P)

    def frame(self, c, spp, s):
        return self.ctx.frame9_dev(self.L, self.cams[c], spp, s, self.tb["rep"])

    def regen(self, n):
        out = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.cs.regenerate(self.v0["g"], self.v0["l"])
            self.R.sync()
            out.append(1000.0 * (time.perf_counter() - t0))
        return summ(out)


class SceneLR3:
    """WL116 LR3 timing workload: VDEN F_10202 table, cameras LD00 / LD01, KLIGHT = 4 emitter samples for edir."""
    name = "lr3"

    def __init__(self):
        import lr3_r115 as A
        import stageB_lr3_r116 as BL
        import views_r115 as VW
        self.A, self.BL = A, BL
        V = VW.load("lr3")
        self.lr = A.LR3(C.C6.C5.LR3_XML)
        with np.load(C.OUT115 / "lr3" / f"table_{C.C6.C5.LR3_PRIMARY}.npz") as z:
            Bt = np.ascontiguousarray(z["B"], np.float32)
        self.lr.set_table(Bt)
        perm = C.C6.shape_permutation(np.asarray(self.lr.ctx.G.POBJ), C.C6.CORRUPT_SEED)
        self.tab, self.tabD = A.P.fl(Bt), A.P.fl(np.ascontiguousarray(Bt[perm]))
        self.cams_ = (V["LD00"]["cam"], V["LD01"]["cam"])
        self.cams = self.cams_
        self.dr = A.dr
        self.info = {"klight": BL.KLIGHT, "init_seconds": self.lr.init_seconds}

    def set_res(self, res):
        self.res = tuple(res)
        self.sens = [self.A.sensor(c, self.res) for c in self.cams_]

    def guides(self, kind, c):
        lr, cam, res, sens = self.lr, self.cams_[c], self.res, self.sens[c]
        if kind == "U":
            return lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
        xn = {"R1": ("R1",), "G": ("edir",), "T": ("edir", "R1"), "D": ("edir", "R1")}[kind]
        tab = self.tabD if kind == "D" else self.tab
        return self.BL.guide_pass_x(lr, cam, res, 4, xn, table=tab, sens=sens)

    def guides_inst(self, kind, c, P):
        xn = {"U": (), "R1": ("R1",), "G": ("edir",), "T": ("edir", "R1")}[kind]
        return gp_lr3(self.lr, self.cams_[c], self.res, 4, xn, self.tab, self.sens[c], P)

    def frame(self, c, spp, s):
        return self.lr.frame9_dev(self.cams_[c], self.res, spp, s, sens=self.sens[c])


def nets(scene):
    sfx = "" if scene == "sss" else "_LR3"
    u = RU.load_am(C.MODELS115 / f"U{sfx}_r0.pt")
    g = R6.load_t(C.MODELS116 / f"G{sfx}_r0.pt")
    t = R6.load_t(C.MODELS116 / f"T{sfx}_r0.pt")
    d = R6.load_t(C.MODELS116 / f"D{sfx}_r0.pt")
    return {"U": u, "G": g, "T": t, "D": d}


def vram(tag):
    torch.cuda.synchronize()
    return {"tag": tag, "torch_allocated_mb": torch.cuda.memory_allocated() / 2 ** 20,
            "torch_reserved_mb": torch.cuda.memory_reserved() / 2 ** 20,
            "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20, "smi": T4.gpu_state()}


def release(S):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    S.dr.flush_malloc_cache()


def measure(S, res, rounds, arounds, warm, with_exec, sidx):
    """one scene x resolution: equality, eager attribution, historical wall group, optional exact-execution wall group."""
    W, H = res
    S.set_res(res)
    N = nets(S.name)
    rec = {"res": [W, H], "vram": []}
    # ---- reference outputs and instrumented-statement equality (camera 0)
    G0 = {k: S.guides(k, 0) for k in ("U", "R1", "G", "T", "D")}
    eq = {}
    for k in ("U", "R1", "G", "T"):
        gi = S.guides_inst(k, 0, Phases("eq", nvtx=False))
        eq[f"guides_{k}_inst_bitwise"] = all(same(G0[k][q], gi[q]) for q in G0[k])
    comps = S.frame(0, 4, C.seed("prof", sidx, 0, 0))
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    ref = {"U": RU.run_u(N["U"], low, high, 4, G0["U"], fused=True)}
    for k in ("G", "T"):
        ref[k] = R6.run_t(N[k], low, high, 4, G0[k], G0[k]["x"], fused=True)
    for k, kind in (("U", "U"), ("G", "T"), ("T", "T")):
        o = recon_inst(kind, N[k], low, high, 4, G0[k], G0[k].get("x"), Phases("eq", nvtx=False))
        eq[f"recon_{k}_inst_bitwise"] = same(o[0], ref[k][0]) and same(o[1], ref[k][1])
    if with_exec:
        for k in ("G", "T"):
            o = RX.run_x(N[k], low, high, 4, G0[k], G0[k]["x"])
            eq[f"recon_{k}x_vs_{k}_bitwise"] = same(o[0], ref[k][0]) and same(o[1], ref[k][1])
            eq[f"recon_{k}x_vs_{k}_maxabs"] = float(max((o[i] - ref[k][i]).abs().max() for i in range(2)))
    rec["equality"] = eq
    log(f"{S.name} {W}x{H} EQUALITY", eq)
    save_inputs(f"{S.name}_{W}x{H}", low, high, G0["U"], G0["G"], G0["T"])
    rec["vram"].append(vram("after_equality"))
    st = {"c": 0}

    def flip():
        st["c"] = 1 - st["c"]
    # ---- (2) attribution: eager instrumented statements, Dr.Jit kernel history (before any CUDA graph exists)
    att = {}
    for k in ("U", "R1", "G", "T"):
        hosts, devs, drk = [], [], []
        for i in range(arounds + 3):
            flip()
            P = Phases(f"{S.name}{W}x{H}/guides_{k}")
            with DrHist(S.dr) as hh:
                torch.cuda.synchronize()
                S.guides_inst(k, st["c"], P)
                torch.cuda.synchronize()
                kk = hh.take()
            if i >= 3:
                hosts.append(P.host)
                devs.append(P.device())
                drk.append(kk)
        att[f"guides_{k}"] = {"host_ms": {q: float(np.median([h[q] for h in hosts])) for q in hosts[0]},
                              "device_span_ms": {q: float(np.median([h[q] for h in devs])) for q in devs[0]},
                              "drjit_kernels": drk[-1],
                              "drjit_device_ms": float(np.median([sum(e["exec_ms"] for e in x) for x in drk]))}
    kinds = [("U", "U", "U"), ("G", "T", "G"), ("T", "T", "T")] + ([("Gx", "X", "G"), ("Tx", "X", "T")] if with_exec else [])
    for name, kind, k in kinds:
        hosts, devs = [], []
        for i in range(arounds + 3):
            P = Phases(f"{S.name}{W}x{H}/recon_{name}")
            torch.cuda.synchronize()
            recon_inst(kind, N[k], low, high, 4, G0[k], G0[k].get("x"), P)
            torch.cuda.synchronize()
            if i >= 3:
                hosts.append(P.host)
                devs.append(P.device())
        att[f"recon_{name}"] = {"host_ms": {q: float(np.median([h[q] for h in hosts])) for q in hosts[0]},
                                "device_span_ms": {q: float(np.median([h[q] for h in devs])) for q in devs[0]}}
    for spp in (1, 4, 8):
        drk = []
        for i in range(arounds + 2):
            flip()
            with DrHist(S.dr) as hh:
                with nvtx(f"A:{S.name}{W}x{H}/frame{spp}/all"):
                    S.frame(st["c"], spp, C.seed("prof", sidx, 2, spp))
                torch.cuda.synchronize()
                kk = hh.take()
            if i >= 2:
                drk.append(kk)
        att[f"frame{spp}"] = {"drjit_device_ms": float(np.median([sum(e["exec_ms"] for e in x) for x in drk])), "drjit_kernels": drk[-1]}
    mem = {}
    for name, fn in (("eager_U", lambda: RU.run_u(N["U"], low, high, 4, G0["U"], fused=True)),
                     ("eager_T", lambda: R6.run_t(N["T"], low, high, 4, G0["T"], G0["T"]["x"], fused=True)),
                     ("guides_U", lambda: S.guides("U", 0)), ("guides_T", lambda: S.guides("T", 0))) + (
            (("eager_Tx", lambda: RX.run_x(N["T"], low, high, 4, G0["T"], G0["T"]["x"])),) if with_exec else ()):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        mem[name] = {"peak_above_resident_mb": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
    rec["attribution"] = att
    rec["vram"].append(vram("after_attribution"))
    release(S)
    # ---- (1) wall, historical statements (uninstrumented), in two groups so that at most two CUDA-graph pools are resident
    # (VRAM budget at 1280 x 720): group H1 = U, T (+ every acquisition and the native frames), group H2 = U, G. D's
    # reconstruction is T's graph with D's weights (identical architecture and statements); only D's acquisition (the deranged
    # table) is timed (guides_D).
    gU_graph = RU.GraphU(N["U"], H=H, W=W)
    rec["wall"], rec["wall_raw_ms"], rec["graph_device"] = {}, {}, {}
    for grp, arms_ in (("H1", ("U", "T")), ("H2", ("U", "G"))):
        torch.cuda.reset_peak_memory_stats()
        gr = {"U": gU_graph}
        for k in arms_[1:]:
            gr[k] = R6.GraphT(N[k], H=H, W=W)
        if "T" in gr:
            o = [t.clone() for t in gr["T"].run(low, high, 4, G0["T"], G0["T"]["x"])]
            rec["equality"]["graphT_vs_eager_bitwise"] = same(o[0], ref["T"][0]) and same(o[1], ref["T"][1])

        def rc(k):
            return (lambda: gr[k].run(low, high, 4, G0[k])) if k == "U" else (lambda: gr[k].run(low, high, 4, G0[k], G0[k]["x"]))

        def sub(k):
            if k == "U":
                return lambda: gr["U"].run(low, high, 4, S.guides("U", st["c"]))
            return lambda: (lambda g: gr[k].run(low, high, 4, g, g["x"]))(S.guides(k, st["c"]))
        if grp == "H1":
            fns = {f"guides_{k}": timed(lambda k=k: S.guides(k, st["c"])) for k in ("U", "R1", "G", "T", "D")}
            fns.update({f"frame{spp}": timed(lambda spp=spp: S.frame(st["c"], spp, C.seed("prof", sidx, 1, spp))) for spp in (1, 4, 8)})
        else:
            fns = {f"guides_{k}": timed(lambda k=k: S.guides(k, st["c"])) for k in ("U", "G")}
        fns.update({f"recon_{k}": timed(rc(k)) for k in arms_})
        fns.update({f"sub_{k}": timed(sub(k)) for k in arms_})
        rng = random.Random(C.seed("timing", sidx, (W % 50) + (0 if grp == "H1" else 50), H % 1000))
        ts = interleaved(fns, rounds, warm, rng, flip)
        for k, v in ts.items():
            rec["wall"][f"{grp}/{k}"] = summ(v)
            rec["wall_raw_ms"][f"{grp}/{k}"] = v
        for k in arms_:
            rec["graph_device"][f"{grp}/recon_{k}"] = graph_device_ms(rc(k), arounds)
        rec["vram"].append(vram(f"wall_group_{grp}"))
        for k in arms_[1:]:
            del gr[k]
        del gr
        release(S)
    rec["memory"] = mem
    if with_exec:
        torch.cuda.reset_peak_memory_stats()
        gx = {"U": gU_graph, "Gx": RX.GraphX(N["G"], H=H, W=W), "Tx": RX.GraphX(N["T"], H=H, W=W)}
        o = [t.clone() for t in gx["Tx"].run(low, high, 4, G0["T"], G0["T"]["x"])]
        rec["equality"]["graphX_vs_eagerT_bitwise"] = same(o[0], ref["T"][0]) and same(o[1], ref["T"][1])

        def rcx(k):
            if k == "U":
                return lambda: gx["U"].run(low, high, 4, G0["U"])
            b = k[0]
            return lambda: gx[k].run(low, high, 4, G0[b], G0[b]["x"])

        def subx(k):
            if k == "U":
                return lambda: gx["U"].run(low, high, 4, S.guides("U", st["c"]))
            b = k[0]
            return lambda: (lambda g: gx[k].run(low, high, 4, g, g["x"]))(S.guides(b, st["c"]))
        fx = {f"recon_{k}": timed(rcx(k)) for k in ("U", "Gx", "Tx")}
        fx.update({f"sub_{k}": timed(subx(k)) for k in ("U", "Gx", "Tx")})
        fx.update({f"guides_{k}": timed(lambda k=k: S.guides(k, st["c"])) for k in ("U", "G", "T")})
        ts = interleaved(fx, rounds, warm, random.Random(C.seed("timing", sidx, 50 + W % 50, H % 1000)), flip)
        rec["wall_exec_group"] = {k: summ(v) for k, v in ts.items()}
        rec["wall_exec_group_raw_ms"] = ts
        rec["graph_device_exec_group"] = {f"recon_{k}": graph_device_ms(rcx(k), arounds) for k in ("U", "Gx", "Tx")}
        rec["vram"].append(vram("exec_wall_group"))
        del gx
    del gU_graph
    release(S)
    log(f"{S.name} {W}x{H}", {k: round(v["median"], 2) for k, v in rec["wall"].items()})
    return rec


def stages(scene, resl, rounds, arounds, warm, with_exec):
    S = SceneSSS() if scene == "sss" else SceneLR3()
    out = {"scene": scene, "info": S.info, "excl_before": T4.exclusive(), "with_exec": with_exec,
           "checkpoints": {k: f"{k}{'' if scene == 'sss' else '_LR3'}_r0" for k in ("U", "G", "T", "D")},
           "device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for i, res in enumerate(resl):
        out[f"{res[0]}x{res[1]}"] = measure(S, res, rounds, arounds, warm, with_exec, (0 if scene == "sss" else 1))
    if scene == "sss":
        out["regen_ms"] = S.regen(5)
    out["excl_after"] = T4.exclusive()
    out["clean"] = bool(out["excl_before"]["ok"] and out["excl_after"]["ok"])
    return out


# ------------------------------------------------------------------------------------------------ authentication
def auth(scene):
    import eval_r115 as E5
    import eval_r116 as EV
    import metrics_r114 as MT
    import roi_r116 as RO
    import common_r114 as C4
    res = {"scene": scene, "protocol116_sha256": C.protocol116_sha(), "protocol116_expected": C.PROTOCOL116_SHA}
    res["protocol116_ok"] = res["protocol116_sha256"] == C.PROTOCOL116_SHA
    sfx = "" if scene == "sss" else "_LR3"
    ck = {}
    for arm in ("T", "G", "D"):
        for k in range(6):
            name = f"{arm}{sfx}_r{k}"
            lg = json.loads((C.MODELS116 / f"{name}_log.json").read_text(encoding="utf-8"))
            h = C.file_sha(C.MODELS116 / f"{name}.pt")
            ck[name] = {"sha256": h, "log_sha256": lg["weights_sha256"], "ok": h == lg["weights_sha256"],
                        "protocol_sha256": lg.get("protocol_sha256")}
    for k in range(6):
        ck[f"U{sfx}_r{k}"] = {"sha256": C.file_sha(C.MODELS115 / f"U{sfx}_r{k}.pt")}
    res["checkpoints"] = ck
    res["checkpoints_ok"] = all(v.get("ok", True) for v in ck.values())
    # replay of sealed decision items
    tag = "Y00" if scene == "sss" else "LG01"
    spp = 4
    S = EV.SSS("CAR1") if scene == "sss" else EV.LR3S()
    arms = EV.Arms(scene, anchors=False)
    v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(tag)
    sub = "CAR1" if scene == "sss" else "lr3"
    stored = json.loads((C.OUT116 / "eval" / sub / f"{tag}_spp{spp}.json").read_text(encoding="utf-8"))
    dev = "cuda"
    refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9], "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
    rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
    xf = EV.xfields(dsc)
    gp = RO.guide_planes(dsc["key"], EV.rgbs(dsc, "rho"), dsc["ok"], g4["normal"], g4["depth"], C.LUMA)
    Td = {k: torch.as_tensor(x, dtype=torch.float32, device=dev) for k, x in refs.items()}
    tbm = RO.tb_masks(torch.as_tensor(ref_mean[3:6] + ref_mean[6:9], dtype=torch.float32, device=dev), Td["high"], Td["low"], gp, C.LUMA)
    masks = dict(hist)
    masks.update(E5.wl115_rois(aux))
    masks["all"] = aux["valid_frac"] > 0
    lum_e1, lum_t = np.tensordot(C.LUMA, refs["e1"], 1), np.tensordot(C.LUMA, refs["total"], 1)
    masks["shadow"] = masks["all"] & (lum_e1 <= EV.SHADOW_FRAC * lum_t)
    for k, m in cls.items():
        masks["cls_" + k] = m
    for k, m in tbm.items():
        masks[k] = m.cpu().numpy() & masks["all"]
    mk = MT.Masks(masks)
    T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs.items()}
    Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
    rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
    cmp, rel = {}, {}
    selfrep = {}
    for r in range(2):
        s = EV.eval_seed(scene, v["index"], spp, r, "CAR1")
        assert s == stored["replicates"][r]["seed"], "eval seed"
        comps = S.frame(cam, spp, s)
        if r == 0:                                   # self-repeat of the native frame and of every reconstruction
            comps2 = S.frame(cam, spp, s)
            selfrep["frame_bitwise"] = bool(torch.equal(comps, comps2))
            selfrep["frame_maxabs"] = float((comps - comps2).abs().max())
        outs, _ = arms.run(comps, spp, g4, S.g8, xf)
        if r == 0:
            outs2, _ = arms.run(comps, spp, g4, S.g8, xf)
            selfrep["recon_bitwise"] = all(bool(torch.equal(outs[a][i], outs2[a][i])) for a in outs for i in range(2))
        for a, (lo, hi) in outs.items():
            if a == "R0":
                continue
            y = lo + hi
            mm = json.loads(json.dumps(MT.roi_metrics(y, T_["total"], rs["total"], mk, EV.GRAD_ROIS), default=float))
            st_ = stored["replicates"][r][a]["total"]
            cmp[f"{a}/rep{r}"] = json.dumps(mm, sort_keys=True) == json.dumps(st_, sort_keys=True)
            rel[f"{a}/rep{r}"] = max(abs(mm[k]["mse"] / st_[k]["mse"] - 1.0) for k in st_ if st_[k]["mse"])
    res["replay"] = {"tag": tag, "spp": spp, "items": len(cmp), "bitwise_equal": int(sum(cmp.values())),
                     "mismatch": [k for k, v_ in cmp.items() if not v_],
                     "max_rel_mse_diff": max(rel.values()), "rel_mse_diff": rel, "self_repeat": selfrep}
    res["replay_ok"] = all(cmp.values())
    log("AUTH", {k: res[k] for k in ("protocol116_ok", "checkpoints_ok", "replay_ok")},
        {k: res["replay"][k] for k in ("items", "bitwise_equal", "max_rel_mse_diff", "self_repeat")})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("auth", "stages"))
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--res", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--attrib-rounds", type=int, default=12)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--exec", action="store_true", help="also measure the WL116A exact-execution operator (Stage B)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    (C.OUT / "stageA").mkdir(parents=True, exist_ok=True)
    if a.cmd == "auth":
        out = auth(a.scene)
    else:
        resl = [tuple(int(x) for x in r.split("x")) for r in (a.res or (["512x512"] if a.scene == "sss" else ["640x360", "512x512", "1280x720"]))]
        out = stages(a.scene, resl, a.rounds, a.attrib_rounds, a.warm, a.exec)
    C.write(C.OUT / "stageA" / f"{a.cmd}_{a.scene}{a.tag}.json", out)
    log("STAGEA_COMPLETE", a.cmd, a.scene)
