"""WL117 current-runtime adapter, SSS fixture (WL115 learned ECRO-CAR on Main WL117's shared runtime).

Native side (unchanged Main code, experiments/ecro_rt117): rt117_rep.Rep statements (context, relation rays, source, dense / CAR
descriptors and support; eager on geometry edits, as Main), gen117.Gen117 generator (compiled head rows, fp32), GPU 'pc' readout-table
assembly (table_b3), and the frame program statements of Rep._frame_prog (Ctx115.prefix2 + 'pc' lookup + float32 per-pixel scatter).
Changed for integration (execution only; recorded in the WL117 contract):
  * the frozen frame takes the CAMERA as explicit inputs (camera-basis Dr.Jit scalars; the pt86.gen_rays statements with variables in
    place of Python constants). Main's frame_b3 captures the camera as a Python constant of the recorded program, so a camera change
    would replay the first camera (the historical stale-camera defect); here a camera change replays the same recording with the new
    inputs. Checked bitwise against the eager statements (devfeas, test_r117);
  * the launch seed is an explicit input (WL113-WL116 'splitmix' rule for evaluation frames; Rep uses seed * 1000003 internally);
  * the context class is desc_r116.Ctx116X (the Denoising subclass chain over tracer115.Ctx115: same scene, tables and statements,
    plus the lam_0 table ALBF and the guide / descriptor methods).
Reconstruction side: the WL116A guide / descriptor statements (acq_r116a.guide_pass_sss) as a frozen Dr.Jit program with the camera,
lights and readout table as explicit inputs, followed by the WL116A torch statements (fields fused); U = WL115 GraphU, G / T / D =
WL116A GraphX (fused TCK).
"""
import time

import common_r117 as C
import rt117_rep as RP                                  # selects the current stack (Mitsuba 3.9.1 / Dr.Jit 1.5.0) BEFORE any tracer import
import gen117 as G

torch, np = RP.torch, RP.np
dr, mi, F, U, PT, NB = RP.dr, RP.mi, RP.F, RP.U, RP.PT, RP.NB
R101 = RP.R101
import core113 as K  # noqa: E402
import desc_r116 as D  # noqa: E402
import acq_r116a as AQ  # noqa: E402
import recon_r116 as R6  # noqa: E402
import surf_r115 as SF  # noqa: E402

RES = RP.C.RES
DEV = RP.DEV
CKPT = {"CAR1": C.REPO / "results" / "ecro_sr115" / "primary" / "stageC" / "CAR1" / "model.pt",
        "CAR2": C.REPO / "results" / "ecro_sr115" / "primary" / "stageC" / "CAR2" / "model.pt"}


def load_car(arm):
    model = RP.MC.ECROCAR().to(DEV)
    model.mat_states = torch.as_tensor(RP.T.C100.materials("sss"), device=DEV)
    model.load_state_dict(torch.load(CKPT[arm], map_location=DEV))
    model.eval()
    return model


def cam_inputs(cam):
    """pt86.cam_basis(cam) as Dr.Jit scalars (float32 of the same float64 values pt86.gen_rays bakes as literals)."""
    o, fwd, right, up, s = PT.cam_basis(cam)
    return {"o": [F(float(x)) for x in o], "fwd": [F(float(x)) for x in fwd], "right": [F(float(x)) for x in right],
            "up": [F(float(x)) for x in up], "s": F(float(s))}


def gen_rays_in(cv, res, b, rng):
    """pt86.gen_rays statements with the camera basis as variables."""
    n = res * res
    lane = dr.arange(U, n * b)
    pix = lane % n
    ii, jj = pix // res, pix % res
    jx, jy = rng.next_float32(), rng.next_float32()
    x = (F(jj) + jx) * (2.0 / res) - 1.0
    y = 1.0 - (F(ii) + jy) * (2.0 / res)
    d = dr.normalize(mi.Vector3f(*[cv["fwd"][k] + cv["s"] * x * cv["right"][k] + cv["s"] * y * cv["up"][k] for k in range(3)]))
    return mi.Ray3f(mi.Point3f(*cv["o"]), d), pix


def lattice_rays_in(cv, nsub):
    """desc_r116.Ctx116.lattice_rays statements with the camera basis as variables."""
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
    d = dr.normalize(mi.Vector3f(*[cv["fwd"][k] + cv["s"] * x * cv["right"][k] + cv["s"] * y * cv["up"][k] for k in range(3)]))
    return mi.Ray3f(mi.Point3f(*cv["o"]), d), m


class _L:
    """light record rebuilt from frozen-function inputs (the pt86.Lights attributes the tracer statements read)."""

    def __init__(self, lp):
        self.n = len(lp["pos"])
        self.pos, self.rgb, self.axis, self.cc = list(lp["pos"]), list(lp["rgb"]), list(lp["axis"]), list(lp["cc"])


def light_inputs(L):
    return {"pos": list(L.pos), "rgb": list(L.rgb), "axis": list(L.axis), "cc": list(L.cc)}


def guide_lanes(ctx, ray, xnames, rep, lights):
    """acq_r116a.guide_pass_sss Dr.Jit statements (after the lattice rays), unchanged -> (lanes dict, sid)."""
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
    return lanes, sid


def guide_post(L, sidt, m, xnames, impl="fused", fused=True):
    """acq_r116a.guide_pass_sss torch statements (after the Dr.Jit pass), unchanged."""
    okb = L["ok"] > 0
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    keys = torch.where(okb, sidt.to(torch.int32), torch.full_like(sidt, -1, dtype=torch.int32)).contiguous()
    g["keys"] = keys
    g["scf"] = SF.scf(keys, fused=fused)
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.C6A.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        g["x"] = AQ._fields(L, xnames, "rw", "ok", impl)
    return g


class State:
    """One transport state (geometry + light) of the current runtime: Rep statements with the Denoising context class, gen117
    factors (kept for light updates), outputs, GPU table, and the frozen programs recorded for this geometry (the tracer bakes the
    sphere centre as a constant, so frozen programs never cross a geometry change)."""

    def __init__(self, geom, light_cfg, model, gen, rev, timings=None):
        T_ = timings if timings is not None else {}
        self.T = T_
        t0 = time.perf_counter()
        self.geom, self.light_cfg, self.model, self.gen = geom, light_cfg, model, gen
        self.light = PT.Lights(light_cfg)
        self.rep = rp = RP.Rep.__new__(RP.Rep)
        rp.model, rp.kind, rp.light = model, "car", self.light
        t = time.perf_counter(); rp.ctx = ctx = D.Ctx116X(geom, "C"); RP.sync(); T_["context_build_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); hit, bn, _ = ctx.state_rays(); RP.sync(); T_["relation_rays_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); rp.gs = gs = RP.M.GeoState(ctx.G, hit, bn, DEV); RP.sync(); T_["geostate_upload_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); rp.src = torch.as_tensor(ctx.source(self.light), device=DEV).unsqueeze(0); RP.sync(); T_["source_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        gs.sup = torch.arange(ctx.N, device=DEV)
        gs.desc = torch.as_tensor(ctx.vhs(), device=DEV)
        RP.sync(); T_["dense_descriptors_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); w, pids, _ = RP.CA.support(ctx); RP.sync(); T_["car_support_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        cd = np.concatenate([RP.GD.vhs_k(ctx, 16, pids), RP.GD.prox_other(ctx, 16, pids=pids, ells=(RP.CA.ELL,))], -1)
        loc = -np.ones(ctx.N, np.int64)
        loc[pids] = np.arange(len(pids))
        ap, asub = np.nonzero(w > 0)
        gs.act_pid = torch.as_tensor(ap, device=DEV)
        gs.act_sub = torch.as_tensor(asub, device=DEV)
        gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], RP.CIM[asub]], device=DEV)
        RP.sync(); T_["car_child_descriptors_ms"] = 1e3 * (time.perf_counter() - t)
        rp.extra = {"w": w, "pids": pids, "ap": ap, "asub": asub, "loc": loc}
        rp.T = T_
        t = time.perf_counter(); self.f = gen.factors(gs); RP.sync(); T_["generator_factors_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); self.meta = rp.table_meta_b3(); RP.sync(); T_["table_meta_ms"] = 1e3 * (time.perf_counter() - t)
        self._apply()
        self.rev = rev
        self._frames, self._guides = {}, {}
        self._cvs = {}
        self.repD = None
        T_["state_total_ms"] = 1e3 * (time.perf_counter() - t0)
        self.T = T_
        st = PT.CD.expand_state(np.atleast_2d(np.asarray(ctx.mats.states, np.float32)))
        rp._CLF = F(np.ascontiguousarray(st.T).ravel())
        dr.eval(rp._CLF)
        self._CL = dict(states=ctx.mats.states, flat=rp._CLF, M=st.shape[0], W=st.shape[1])
        ctx._lt = self.light

    def cv(self, cam):
        """frozen-program camera inputs, built once per camera record (the values are exact functions of the record)."""
        k = repr(sorted((a, tuple(b) if isinstance(b, (list, tuple)) else b) for a, b in cam.items()))
        if k not in self._cvs:
            self._cvs[k] = cam_inputs(cam)
        return self._cvs[k]

    def _apply(self):
        """generator outputs from the cached factors + current source, GPU table assembly (light updates re-run only this)."""
        t = time.perf_counter()
        self.outs = self.gen.outputs(self.f, self.rep.gs, self.rep.src)
        self.flat = self.rep.table_b3(self.outs, self.meta)
        self.Td = R101.t2d(self.flat)
        RP.sync()
        self.T["outputs_table_ms"] = 1e3 * (time.perf_counter() - t)

    def set_light(self, light_cfg):
        """native source update (factors reused: linear in the source); invalidates every light-dependent product."""
        t = time.perf_counter()
        self.light_cfg = light_cfg
        self.light = PT.Lights(light_cfg)
        self.rep.light = self.light
        self.rep.ctx._lt = self.light
        self.rep.src = torch.as_tensor(self.rep.ctx.source(self.light), device=DEV).unsqueeze(0)
        self._apply()
        self.repD = None
        return 1e3 * (time.perf_counter() - t)

    def rep_dict(self, corrupt=False):
        if not corrupt:
            return {"kind": "pc", "Kp": self.meta["Kp"], "off": self.meta["off"], "T": self.Td}
        if self.repD is None:                          # D control: core113.corrupt_car of this state's tables (host assembly)
            ex = self.rep.extra
            B, Bs, Bc = self.outs
            T4 = Bs[0].float().cpu().numpy()
            T16 = RP.T.upsample(T4[ex["pids"]], 4, 16).copy()
            bc = Bc[0].float().cpu().numpy()
            for a_, (p, s_) in enumerate(zip(ex["ap"], ex["asub"])):
                T16[ex["loc"][p], RP.CIM[s_]] = bc[a_]
            tb = {"T4": T4, "T16": T16, "w": ex["w"], "pids": ex["pids"], "B": B[0].float().cpu().numpy(), "Bq": np.zeros(1, np.float32)}
            tb["Bq"] = np.zeros_like(tb["B"])
            self.repD = K.corrupt_car(tb, np.asarray(self.rep.ctx.G.PSID), C.C6A.C6.CORRUPT_SEED)["rep"]
        return self.repD

    def _bind(self, tab):
        self.rep._bind(tab)

    def tabs(self):
        R101._CL.update(self._CL)
        return self.rep._tabs()

    # ---------------------------------------------------------------- native frame (RAW)
    def _frame_prog(self, scene, tab, lp, Kp, off, Tt, sd, cv, res_spp):
        res, spp = res_spp
        ctx = self.rep.ctx
        ctx.scene = scene
        self._bind(tab)
        lt = _L(lp)
        n = res * res
        N = n * spp
        rng = R101.pcg_046(N, sd, mi.UInt64(0))
        ray, pix = gen_rays_in(cv, res, spp, rng)
        out, cap = ctx.prefix2(ray, rng, lt)
        val = ctx.lookup({"kind": "pc", "Kp": Kp, "off": off, "T": Tt}, cap)
        th, act = cap["thr"], cap["act"]
        vals = dict(out)
        for c, (tc, vc) in enumerate(zip((th.x, th.y, th.z), val)):
            vals[f"x|{c}"] = dr.select(act, tc * vc, 0.)
        keys = sorted(vals)
        bufs = []
        for k_ in keys:
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, vals[k_], pix)
            bufs.append(buf)
        return bufs

    def frame(self, cam, spp, sd, frozen=True):
        """-> torch (9, H, W) float32 means [E1, E2, HIGH]; sd = the launch seed (one launch, spp <= 64)."""
        key = (RES, spp)
        if key not in self._frames:
            self._frames[key] = R101.maybe_freeze(lambda scene, tab, lp, Kp, off, Tt, sd_, cv: self._frame_prog(scene, tab, lp, Kp, off, Tt, sd_, cv, key)) \
                if frozen else (lambda scene, tab, lp, Kp, off, Tt, sd_, cv: self._frame_prog(scene, tab, lp, Kp, off, Tt, sd_, cv, key))
        out = self._frames[key](self.rep.ctx.scene, self.tabs(), light_inputs(self.light), self.meta["Kp"], self.meta["off"], self.Td,
                                dr.opaque(mi.UInt64, int(sd)), self.cv(cam))
        dr.eval(out)
        dr.sync_thread()
        return torch.stack([b.torch() for b in out]).view(9, RES, RES) * (1.0 / spp)

    # ---------------------------------------------------------------- guides and descriptors (reconstruction acquisition)
    def _guide_prog(self, scene, tab, lp, Kp, off, Tt, cv, xnames):
        ctx = self.rep.ctx
        ctx.scene = scene
        self._bind(tab)
        ray, m = lattice_rays_in(cv, 4)
        lanes, sid = guide_lanes(ctx, ray, xnames, {"kind": "pc", "Kp": Kp, "off": off, "T": Tt}, _L(lp))
        keys = sorted(lanes)
        return [lanes[k] for k in keys] + [sid]

    def guides(self, cam, xnames=(), corrupt=False, frozen=True, impl="fused"):
        xnames = tuple(xnames)
        key = (xnames, frozen)
        if key not in self._guides:
            f = lambda scene, tab, lp, Kp, off, Tt, cv: self._guide_prog(scene, tab, lp, Kp, off, Tt, cv, xnames)
            self._guides[key] = R101.maybe_freeze(f) if frozen else f
        rep = self.rep_dict(corrupt)
        out = self._guides[key](self.rep.ctx.scene, self.tabs(), light_inputs(self.light), rep["Kp"], rep["off"], rep["T"], self.cv(cam))
        dr.eval(out)
        dr.sync_thread()
        names = sorted(_lane_names(xnames))
        m = 16
        L = {k: out[i].torch().view(m, RES, RES) for i, k in enumerate(names)}
        sidt = out[-1].torch().view(m, RES, RES)
        return guide_post(L, sidt, m, xnames, impl)

    def guides_eager_wl116a(self, cam, xnames=(), corrupt=False, impl="fused"):
        """the WL116A function itself (acq_r116a.guide_pass_sss: eager statements, Python camera constants) on this state."""
        rep = self.rep_dict(corrupt)
        return AQ.guide_pass_sss(self.rep.ctx, cam, 4, tuple(xnames), rep, self.light, impl=impl)


def _lane_names(xnames):
    k = ["ok", "t", "n0", "n1", "n2", "a0", "a1", "a2"]
    if any(x in ("R1", "R1D") for x in xnames):
        k += ["rw", "r0", "r1", "r2"]
    if "edir" in xnames:
        k += ["e0", "e1", "e2"]
    return k


class Runtime:
    """Current-runtime SSS renderer with explicit transport revisions: geometry_rev (state rebuild), light_rev (source update)."""

    def __init__(self, arm="CAR1", compile=True):
        self.arm = arm
        self.model = load_car(arm)
        self.gen = G.Gen117(self.model, "car", compile=compile)
        self.state = None
        self.geometry_rev = 0
        self.light_rev = 0

    def set_state(self, geom, light_cfg):
        self.geometry_rev += 1
        self.light_rev += 1
        self.state = None
        torch.cuda.empty_cache()
        self.state = State(geom, light_cfg, self.model, self.gen, (self.geometry_rev, self.light_rev))
        return self.state

    def set_light(self, light_cfg):
        self.light_rev += 1
        ms = self.state.set_light(light_cfg)
        self.state.rev = (self.geometry_rev, self.light_rev)
        return ms

    @property
    def revision(self):
        return (self.geometry_rev, self.light_rev)

    def frame(self, cam, spp, sd, frozen=True):
        return self.state.frame(cam, spp, sd, frozen=frozen)

    def guides(self, cam, xnames=(), corrupt=False, frozen=True, impl="fused"):
        return self.state.guides(cam, xnames, corrupt=corrupt, frozen=frozen, impl=impl)
