"""WL117 current-runtime adapter, LR3 (WL114C VDEN F_10202 on Main WL117's shared runtime; static only, glass removed).

Native side (unchanged Main code): rt117_lr3.LR3 in mode B3 (frozen state / source programs, gen117 generator + apply as CUDA graphs,
DLPack table hand-off). The scene keeps its 25 XML shapes (load_file optimize=False on Mitsuba >= 3.7, Main's adapter fix), the relation
is the stored WL114A geometry relation (as eval114c / WL115), the source is SceneLights(64).
Changed for integration (execution only): the frozen frame and the guide program take the CAMERA as an explicit input (a Mitsuba
perspective sensor object traversed by dr.freeze; Main's frame uses the scene's own sensor), with the lr3_r115.LR3.gen_rays /
frame9_dev statements (launch seed lr3_r115.launch_seed, splitmix) and the stageB_lr3_r116.guide_pass_x statements. R1 reads the table
this runtime generates (the current representation's own state); R1D reads its rows through WL116's within-object derangement.
"""
import time

import common_r117 as C
import rt117_lr3 as RL                                  # selects the current stack BEFORE any other Mitsuba import

torch, np = RL.torch, RL.np
dr, mi, F, U, I32 = RL.dr, RL.mi, RL.F, RL.U, RL.I32
E, P = RL.E, RL.P
import lr3_r115 as A  # noqa: E402
import stageB_lr3_r116 as BL  # noqa: E402
import acq_r116a as AQ  # noqa: E402
import surf_r115 as SF  # noqa: E402

DEV = RL.DEV
CKPT = C.REPO / "results" / "ecro_lr3_114c" / "server" / "VDEN" / "F_10202" / "model.pt"


def guide_lanes(lr3ctx, scene, sens, res, nsub, xnames, table):
    """stageB_lr3_r116.guide_pass_x Dr.Jit statements (acq_r116a.guide_pass_lr3), unchanged, with the scene and sensor as values."""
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
    si = scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    key = dr.select(si.is_valid(), I32(dr.reinterpret_array(U, si.shape)), I32(-1))       # lr3_r115.LR3.shape_key
    d = ray.d
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f"n{q}"] = dr.select(ok, comp, 0.)
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    for c, comp in enumerate((a.x, a.y, a.z)):
        lanes[f"a{c}"] = dr.select(ok, comp, 0.)
    ctx = lr3ctx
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
        i3 = (p * P.NB + bn) * 3
        lanes["rw"] = dr.select(fr, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(fr, dr.gather(F, table, i3 + c, fr), 0.)
    if "edir" in xnames:
        Ev = [F(0.), F(0.), F(0.)]
        for j in range(BL.KLIGHT):
            vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
            u = mi.Point2f((F(sub) + (j + 0.5) / BL.KLIGHT) / m, vv - dr.floor(vv))
            ds, ew = scene.sample_emitter_direction(si, u, True, okp)
            cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
            on = okp & (ds.pdf > 0)
            for c, ch in enumerate((ew.x, ew.y, ew.z)):
                Ev[c] = Ev[c] + dr.select(on, ch * cosv, 0.) * (1.0 / BL.KLIGHT)
        lanes["ew"] = dr.select(okp, F(1.), F(0.))
        for c in range(3):
            lanes[f"e{c}"] = Ev[c]
    return lanes, key


def guide_post(L, keys, res, m, xnames, impl="fused", fused=True):
    """stageB_lr3_r116.guide_pass_x torch statements (acq_r116a.guide_pass_lr3), unchanged."""
    W, H = res
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"keys": keys, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    g["scf"] = SF.scf(keys, fused=fused)
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.C6A.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        g["x"] = AQ._fields(L, xnames, "rw", "ew", impl)
    return g


def _lane_names(xnames):
    k = ["ok", "t", "n0", "n1", "n2", "a0", "a1", "a2"]
    if any(x in ("R1", "R1D") for x in xnames):
        k += ["rw", "r0", "r1", "r2"]
    if "edir" in xnames:
        k += ["ew", "e0", "e1", "e2"]
    return k


class Runtime:
    """Current-runtime LR3 renderer at one resolution (static geometry; the transport table changes only through update())."""

    def __init__(self, res=(640, 360), timings=None):
        self.res = tuple(res)
        self.T = timings if timings is not None else {}
        t = time.perf_counter()
        self.lr = lr = RL.LR3(str(CKPT), mode="B3", graph=True, res=self.res, timings=self.T)
        lr.init_state()
        E.sync()
        self.T["init_total_ms"] = 1e3 * (time.perf_counter() - t)
        self.perm = torch.as_tensor(C.C6A.C6.shape_permutation(np.asarray(lr.ctx.G.POBJ), C.C6A.C6.CORRUPT_SEED), device=DEV)
        self.BD = self.BdD = None
        self.revision = (1, 1)                         # (geometry_rev, transport_rev); the LR3 geometry is static
        self._frames, self._guides = {}, {}
        self._sensor, self._params, self._cam_cur = None, None, None
        self.sensor_mode = "persistent"                 # 'fresh' = WL117 pre-amendment behaviour (one sensor object per camera)
        self._sens = {}

    def _corrupt(self):
        """D control table (WL116's within-object derangement of this runtime's CURRENT table rows), rebuilt after an update."""
        if self.BdD is None:
            self.BD = self.lr.B[self.perm].contiguous()
            torch.cuda.synchronize()
            self.BdD = E.t2d(self.BD.reshape(-1))
        return self.BdD

    def update(self, kind):
        """Native transport update with Main's lifecycle components (the rt117_lr3 op_source_update / op_full_recompute statements
        without the frame): 'source' = light input -> apply graph -> hand-off; 'full' = relation rays -> source -> generator + apply
        graph -> hand-off. The table changes -> transport revision + 1 (R1 / R1D / edir caches invalid; geometry guides stay valid).
        -> component times (ms)."""
        lr = self.lr
        T = {}
        t0 = time.perf_counter()
        if kind == "full":
            t = time.perf_counter()
            hit, dbin = lr.relation_full()
            lr.set_relation(hit, dbin)
            E.sync()
            T["relation_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        s = lr.source()
        E.sync()
        T["source_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        B = lr.generate_apply_graph(lr.gs.hit, lr.gs.dbin, s) if kind == "full" else lr.apply_graph(s)
        E.sync()
        T["generator_table_ms" if kind == "full" else "apply_table_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        lr.B, lr.s = B, s
        lr.Bd = lr.handoff(B)
        E.sync()
        T["handoff_ms"] = 1e3 * (time.perf_counter() - t)
        self.BD = self.BdD = None
        self.revision = (self.revision[0], self.revision[1] + 1)
        T["total_ms"] = 1e3 * (time.perf_counter() - t0)
        return T

    def sensor(self, cam):
        """the camera as a frozen-program input. 'persistent' (Amendment 1): ONE perspective sensor per runtime whose to_world / x_fov
        are set through mi.traverse for each camera record (lr3_r115.sensor's look_at / fov values), so a new camera is a new input
        VALUE of the same object and never re-records the frozen programs; 'fresh': one lr3_r115.sensor object per camera (the
        pre-amendment adapter; every new camera re-records). Rays are bitwise equal between the two (devcam_r117)."""
        k = repr(sorted((a, tuple(b) if isinstance(b, (list, tuple)) else b) for a, b in cam.items()))
        if self.sensor_mode == "fresh":
            if k not in self._sens:
                self._sens[k] = A.sensor(cam, self.res)
            return self._sens[k]
        if self._sensor is None:
            self._sensor = A.sensor(cam, self.res)
            self._params = mi.traverse(self._sensor)
            self._cam_cur = k
        elif k != self._cam_cur:
            p = self._params
            p["to_world"] = mi.ScalarTransform4f().look_at(origin=cam["origin"], target=cam["target"], up=cam.get("up", [0, 1, 0]))
            p["x_fov"] = float(cam["fov_deg"])
            p.update()
            self._cam_cur = k
        return self._sensor

    def _frame_prog(self, scene, tab, Bd, sd, sens, bb):
        """lr3_r115.LR3.frame9_dev launch statements (rt117_lr3 frame program with the camera sensor as an input)."""
        lr = self.lr
        lr._bind(scene, tab)
        c = lr.ctx
        W, H = self.res
        n = W * H
        N = n * bb
        rng = mi.PCG32(size=N, initstate=sd, initseq=mi.UInt64(0))
        lane = dr.arange(U, N)
        pix = lane % n
        jx, jy = rng.next_float32(), rng.next_float32()
        pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
        ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        out, _ = c.trace(mi.Ray3f(ray), N, rng, sd, "MI", 2, lr.L, "ecro", B=Bd)
        names = [f"{nm}{ch}" for nm in ("e1", "e2", "hl") for ch in range(3)]
        bufs = []
        for k_ in names:
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, out.get(k_, F(0.0)), pix)
            bufs.append(buf)
        return bufs

    def frame(self, cam, spp, sd, frozen=True, sens=None):
        """-> torch (9, H, W) float32 means of ONE launch of spp samples per pixel; sd = the launch seed (frame9_dev launches spp <= 16
        at b = 16; references use launches of 64 as frame9 b = 64). sens: an explicit Mitsuba sensor instead of the camera record
        (timing only: Main's own scene sensor for the RAW-overhead comparison)."""
        assert spp <= 64
        key = (spp, frozen)
        if key not in self._frames:
            f = lambda scene, tab, Bd, sd_, sens: self._frame_prog(scene, tab, Bd, sd_, sens, spp)
            self._frames[key] = E.maybe_freeze(f) if frozen else f
        out = self._frames[key](self.lr.scene, self.lr.tabs(), self.lr.Bd, dr.opaque(mi.UInt64, int(sd)), sens if sens is not None else self.sensor(cam))
        dr.eval(out)
        dr.sync_thread()
        W, H = self.res
        return torch.stack([b.torch() for b in out]).view(9, H, W) * (1.0 / spp)

    def _guide_prog(self, scene, tab, table, sens, xnames):
        lr = self.lr
        lr._bind(scene, tab)
        lanes, key = guide_lanes(lr.ctx, scene, sens, self.res, 4, xnames, table)
        return [lanes[k] for k in sorted(lanes)] + [key]

    def guides(self, cam, xnames=(), corrupt=False, frozen=True, impl="fused", sens=None):
        xnames = tuple(xnames)
        key = (xnames, frozen)
        if key not in self._guides:
            f = lambda scene, tab, table, sens: self._guide_prog(scene, tab, table, sens, xnames)
            self._guides[key] = E.maybe_freeze(f) if frozen else f
        out = self._guides[key](self.lr.scene, self.lr.tabs(), self._corrupt() if corrupt else self.lr.Bd, sens if sens is not None else self.sensor(cam))
        dr.eval(out)
        dr.sync_thread()
        W, H = self.res
        m = 16
        names = sorted(_lane_names(xnames))
        L = {k: out[i].torch().view(m, H, W) for i, k in enumerate(names)}
        keys = out[-1].torch().view(m, H, W).to(torch.int32).contiguous()
        return guide_post(L, keys, self.res, m, xnames, impl)
