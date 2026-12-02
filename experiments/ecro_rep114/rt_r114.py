"""WL114 runtime layer over the imported WL115 ECRO-CAR stack (through WL113's core113; nothing imported is edited).

Experiment-local, read-only reconstruction interfaces (no transport statement changed):
  * CarState: a resident transport model (CAR1 / CAR2 / B1 / historical) and the native complete regeneration of its tables
    for a geometry / light state (evalD115.learned_car + core113.learned_tables statements with the model kept loaded, so
    that an edit does not include checkpoint I/O); per-phase timing (state rays, descriptors, model, table assembly).
  * Ctx114(core113.Ctx113):
      frame9      native camera frame (Ctx113.frame = Ctx115.prefix2 + CAR readout, splitmix launch seeds) -> component means
                  (9,H,W) = E1, E2, HIGH (camera events 3..24 through the table), float64 host;
      frame9_dev  the same statements with the pixel accumulation kept on the device (torch), for E2E timing;
      guide_pass  one deterministic primary-ray pass on an nsub x nsub sub-pixel-centre lattice: the historical geometry
                  guides (render105.aux_buffers / engine_r111.pack statements: per-shape coverage (9), mean camera-facing
                  geometric normal and hit distance over valid sub-pixels, valid fraction), optionally the WL114 material
                  descriptor (the evaluated reflectance of the actually hit surface: lambert albedo lam_0 of the patch's
                  material state; mean over hit sub-pixels (3) and the sub-pixel std of its luminance (1)), and for the
                  evaluation ROIs the centre-ray ids (shape, patch, CAR cell, direction bin), position and albedo.
                  Reductions are fixed-order sums over the sub-pixel axis on the device (deterministic; no atomics).
Material ids never enter a reconstructor as identities; only the continuous reflectance does.
"""
import math
import time

import numpy as np

import common_r114 as C
import core113 as K

T, PT, dr, mi, F, U = K.T, K.PT, K.dr, K.mi, K.F, K.U
CA, GD, ED = K.CA, K.GD, K.ED
N, NB = K.N, K.NB
RES = C.RES
SID_SPHERE = T.SID_SPHERE


def sync():
    dr.sync_thread()
    import torch
    torch.cuda.synchronize()


def arm_path(name):
    a = K.arms()
    return a[name]


# ------------------------------------------------------------------------------------------------ transport state
class CarState:
    """Resident learned transport model + native complete regeneration of its tables per state."""

    def __init__(self, name="CAR1"):
        import torch
        import model86 as M
        import model115 as MC
        self.torch, self.M = torch, M
        self.name = name
        self.path = arm_path(name)
        self.kind = "car" if name.startswith("CAR") else "dense"
        if self.kind == "car":
            m = MC.ECROCAR().cuda()
        else:
            m = M.ECRO().cuda()
        m.mat_states = torch.as_tensor(T.C100.materials("sss"), device="cuda")
        if self.kind == "car":
            m.load_state_dict(torch.load(self.path, map_location="cuda"))
            m.eval()
        self.model = m
        self.key = None
        self.revision = 0

    def regenerate(self, geom, light_cfg):
        """Complete regeneration for (geom, light): returns dict(rep, T4, T16, w, pids, B, Bq) and per-phase seconds.
        Statements of evalD115.learned_car / core113.learned_tables (CAR kind); the model is resident."""
        torch, M = self.torch, self.M
        tm = {}
        t0 = time.perf_counter()
        ctx = T.Ctx115(geom, "C")
        hit, bn, _ = ctx.state_rays()
        gs = M.GeoState(ctx.G, hit, bn, torch.device("cuda"))
        src = torch.as_tensor(ctx.source(PT.Lights(light_cfg)), device="cuda").unsqueeze(0)
        sync()
        tm["state_rays_source"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        desc = ctx.vhs()
        gs.sup = torch.as_tensor(np.arange(N), device="cuda")
        gs.desc = torch.as_tensor(desc, device="cuda")
        w, pids, m = CA.support(ctx)
        cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
        loc = -np.ones(N, np.int64)
        loc[pids] = np.arange(len(pids))
        ap, asub = np.nonzero(w > 0)
        gs.act_pid = torch.as_tensor(ap, device="cuda")
        gs.act_sub = torch.as_tensor(asub, device="cuda")
        gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], ED.CHILD[asub]], device="cuda")
        sync()
        tm["descriptors_support"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        with torch.no_grad():
            f = self.model.factors(gs)
            B, Bs, Bc = self.model.outputs_car(f, gs, src)
            u = torch.einsum("nmcr,lnmc->lncr", f["c"], src)
            Bq = torch.einsum("ndcr,lncr->lndc", f["a"], u)
        torch.cuda.synchronize()
        tm["model"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        T4 = Bs[0].float().cpu().numpy()
        T16 = T.upsample(T4[pids], 4, 16).copy()
        Bc = Bc[0].float().cpu().numpy()
        for a_, (p, s_) in enumerate(zip(ap, asub)):
            T16[loc[p], ED.CHILD[s_]] = Bc[a_]
        out = {"T4": T4.astype(np.float32), "T16": T16.astype(np.float32), "w": w, "pids": pids,
               "B": B[0].float().cpu().numpy().astype(np.float32), "Bq": Bq[0].float().cpu().numpy().astype(np.float32)}
        out["rep"] = CA.rep(out["T4"], out["T16"], out["w"], out["pids"])
        dr.eval(out["rep"]["T"], out["rep"]["Kp"], out["rep"]["off"])
        sync()
        tm["table_assembly"] = time.perf_counter() - t0
        del ctx, f, gs
        return out, tm


# ------------------------------------------------------------------------------------------------ camera programs
class Ctx114(K.Ctx113):

    def __init__(self, geom, semantics="C"):
        super().__init__(geom, semantics)
        st = np.asarray(self.mats.states, np.float32)
        self.ALB = np.stack([st[:, 0], st[:, 8], st[:, 16]], 1)              # lam_0 per material state, RGB
        self.ALBF = F(np.ascontiguousarray(self.ALB.ravel()))

    # ---------------------------------------------------------------- frames
    def frame9(self, lights, cam, spp, seed_, rep, b=64):
        """Native frame (Ctx113.frame, splitmix launches, readout of `rep`) -> (9,H,W) float64 host: E1, E2, HIGH."""
        img = self.frame(lights, cam, RES, spp, int(seed_), {"H": rep}, seed_mode="splitmix", b=b)
        return np.concatenate([img["e1"], img["e2"], img["H"]], -1).transpose(2, 0, 1)

    def frame9_dev(self, lights, cam, spp, seed_, rep, b=64):
        """frame9 statements with the per-pixel accumulation kept on the device -> torch (9,H,W) float32 means."""
        import torch
        n = RES * RES
        bufs = [dr.zeros(F, n) for _ in range(9)]
        for launch, done in enumerate(range(0, spp, b)):
            bb = min(b, spp - done)
            Nl = n * bb
            sd = dr.opaque(mi.UInt64, K.launch_seed(int(seed_), launch, "splitmix"))
            rng = mi.PCG32(size=Nl, initstate=sd, initseq=mi.UInt64(0))
            ray, pix = PT.gen_rays(cam, RES, bb, rng)
            out, cap = self.prefix2(ray, rng, lights)
            dr.eval(cap["pid"], cap["bin"], cap["a"], cap["b"], cap["p"], cap["w"], cap["thr"], cap["act"], pix,
                    list(out.values()))
            dr.sync_thread()
            val = self.lookup(rep, cap)
            th, act = cap["thr"], cap["act"]
            hv = [dr.select(act, tc * vc, 0.) for tc, vc in zip((th.x, th.y, th.z), val)]
            vals = [out[f"e1{c}"] for c in range(3)] + [out[f"e2{c}"] for c in range(3)] + hv
            dr.eval(vals)
            dr.sync_thread()
            for k_ in range(9):
                dr.scatter_reduce(dr.ReduceOp.Add, bufs[k_], vals[k_], pix)
        dr.eval(bufs)
        dr.sync_thread()
        t = torch.stack([b_.torch() for b_ in bufs]).view(9, RES, RES) * (1.0 / spp)
        return t

    # ---------------------------------------------------------------- guides / material descriptor / ROI ids
    def guide_pass(self, cam, nsub, material=True, ids=False, rep=None):
        """-> dict of torch GPU tensors. cover (9,H,W), normal (3,H,W), depth (H,W), valid_frac (H,W); with material:
        alb (3,H,W) mean lam_0 over hit sub-pixels, alb_std (H,W) std of its luminance over hit sub-pixels; with ids (ROI
        evaluation only; rep required for CAR cells): sid, pid, cell, bin (int64, centre sub-pixel; -1 miss), p (H,W,3),
        alb_c (3,H,W) centre albedo, cell_mixed / pid_mixed (bool: hit sub-pixels on > 1 CAR cell / patch)."""
        import torch
        o, fwd, right, up, s = PT.cam_basis(cam)
        n = RES * RES
        m = nsub * nsub
        lane = dr.arange(U, n * m)
        pix = lane % n
        sub = lane // n
        ii, jj = pix // RES, pix % RES
        jx = (F(sub % nsub) + 0.5) / nsub
        jy = (F(sub // nsub) + 0.5) / nsub
        x = (F(jj) + jx) * (2.0 / RES) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / RES)
        d = dr.normalize(mi.Vector3f(*[float(fwd[k]) + s * x * float(right[k]) + s * y * float(up[k]) for k in range(3)]))
        ray = mi.Ray3f(mi.Point3f(*[F(float(o[k])) for k in range(3)]), d)
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        ok = si.is_valid()
        sid = dr.select(ok, U(self.shape_id(si)), U(15))
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
        for q, comp in enumerate((nn.x, nn.y, nn.z)):
            lanes[f"n{q}"] = dr.select(ok, comp, 0.)
        need_pid = material or ids
        if need_pid:
            pid, bn = self.patch_bin(si, dr.minimum(sid, U(8)), -ray.d)
            mid = dr.gather(U, self.PMATU, pid, ok)
            for c in range(3):
                lanes[f"a{c}"] = dr.select(ok, dr.gather(F, self.ALBF, mid * 3 + c, ok), 0.)
        if ids:
            assert rep is not None
            a_, b_ = self.subcoord(si, pid)
            Kp = dr.gather(U, rep["Kp"], pid, ok)
            off = dr.gather(U, rep["off"], pid, ok)
            cell = off // NB + self.sub_k(a_, b_, Kp)
            lanes_i = {"sid": sid, "pid": dr.select(ok, pid, U(2 ** 31)), "cell": dr.select(ok, cell, U(2 ** 31)),
                       "bin": dr.select(ok, bn, U(2 ** 31))}
            for q, comp in enumerate((si.p.x, si.p.y, si.p.z)):
                lanes[f"p{q}"] = dr.select(ok, comp, 0.)
        keys = sorted(lanes)
        dr.eval([lanes[k] for k in keys], *([lanes_i[k] for k in sorted(lanes_i)] if ids else []), sid)
        dr.sync_thread()
        L = {k: lanes[k].torch().view(m, RES, RES) for k in keys}
        sidt = sid.torch().view(m, RES, RES).long()
        okb = L["ok"] > 0
        cnt = L["ok"].sum(0)
        w = cnt.clamp(min=1.0)
        cover = torch.stack([((sidt == c) & okb).float().sum(0) for c in range(9)]) / m
        g = {"cover": cover, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w,
             "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
        if material:
            alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)          # (m,3,H,W)
            g["alb"] = alb.sum(0) / w
            lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
            mean_l = lum.sum(0) / w
            g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
        if ids:
            c0 = (nsub // 2) * nsub + nsub // 2
            I = {k: lanes_i[k].torch().view(m, RES, RES).long() for k in lanes_i}
            miss = ~okb
            for k in ("pid", "cell"):
                v = I[k]
                big = 2 ** 31
                vmin = torch.where(miss, torch.full_like(v, big), v).amin(0)
                vmax = torch.where(miss, torch.full_like(v, -1), v).amax(0)
                g[f"{k}_mixed"] = (vmax >= 0) & (vmin != vmax)
            for k in ("sid", "pid", "cell", "bin"):
                v = I[k][c0]
                g[k] = torch.where(okb[c0], v, torch.full_like(v, -1))
            g["p"] = torch.stack([L[f"p{q}"][c0] for q in range(3)], -1)
            g["alb_c"] = torch.stack([L[f"a{c}"][c0] for c in range(3)])
        return g

    def aux(self, cam, rep, nsub=8):
        """Evaluation ROI inputs (numpy): 8 x 8 guides + material + centre ids (rt_r114.guide_pass(ids=True))."""
        g = self.guide_pass(cam, nsub, material=True, ids=True, rep=rep)
        out = {k: v.cpu().numpy() for k, v in g.items()}
        dr.flush_malloc_cache()
        return out


def to_np(g):
    return {k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in g.items()}
