"""WL112 read-only transport instrumentation on top of the frozen WL111 engine (engine_r111, itself the frozen rt101
statements with the camera as a program input).

Taps (no new random numbers, no new rays, no change of any radiance statement):
  frame tap (G1)   _frame_prog statements unchanged; AFTER rt.trace returns, the per-sample component values also feed
                   per-pixel sums of squares of the LOW-sample and HIGH-sample luminance (2 extra scatters).
  guide tap (R1)   _pack_prog statements unchanged; at the sub-sample primary hits the pass already traces, patch_bin of the
                   view direction (the trace's own statement at vertex 1) and a gather of the current table B. Front-facing
                   test = the trace's own (wi.z > 1e-6). R1 = mean over the sub x sub sub-samples (misses / back faces
                   contribute 0, like radiance).
  Rq (diagnostic)  Bq = a . (c . s), the first two einsums of model86.apply (unchanged statements), read at the same
                   lookup; a per-transport-revision table.
"""
import common_r112  # noqa: F401  (paths)
import engine_r111 as E

R, mi, dr, torch, PT = E.R, E.mi, E.dr, E.torch, E.PT
F, U, I32, UI64 = E.F, E.U, E.I32, E.UI64
RES, NPIX = E.RES, E.NPIX
NB = PT.NB
LUMA = (0.2126, 0.7152, 0.0722)


class InstEngine(E.Engine):
    # ---------------------------------------------------------------- frame tap
    def _frame_prog_inst(self, scene, tab, lp, Bd, seed, ca, spp):
        """engine_r111.Engine._frame_prog statements + the G1 tap."""
        rt = self.rt
        rt._bind(tab)
        ct = E.cam_split(ca)
        n = RES * RES
        N = n * spp
        lt = rt.lt
        lt.pos, lt.rgb, lt.axis, lt.cc = list(lp["pos"]), list(lp["rgb"]), list(lp["axis"]), list(lp["cc"])
        sd = UI64(seed)
        rng = R.pcg_046(N, sd, UI64(0))
        ray, pix = E.gen_rays_dyn(ct, RES, spp, rng)
        out, _ = rt.trace(ray, N, rng, sd, "ER", 2, lt, "ecro", B=Bd)
        keys = sorted(out)
        # ---- tap: per-sample luminance of LOW (e1 + e2) and HIGH (hl), squared
        low = [out[f"e1{c}"] + out[f"e2{c}"] for c in range(3)]
        lum_low = LUMA[0] * low[0] + LUMA[1] * low[1] + LUMA[2] * low[2]
        lum_high = LUMA[0] * out["hl0"] + LUMA[1] * out["hl1"] + LUMA[2] * out["hl2"]
        extra = [lum_low * lum_low, lum_high * lum_high]
        if spp == 1:
            return [out[k] for k in keys] + extra
        bufs = []
        for k in keys:
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, out[k], pix)
            bufs.append(buf)
        for v in extra:
            buf = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, buf, v, pix)
            bufs.append(buf)
        return bufs

    def frame_raw_inst(self, cam, spp, seed_value):
        key = ("frame_inst", spp)
        if key not in self._f:
            self._f[key] = R.maybe_freeze(lambda scene, tab, lp, Bd, sd, ca: self._frame_prog_inst(scene, tab, lp, Bd, sd, ca, spp))
        rt = self.rt
        out = self._f[key](rt.scene, rt.tabs(), rt.light_args(), self.Bd, dr.opaque(UI64, seed_value), E.cam_array(cam))
        dr.eval(out)
        return out

    def frame_inst(self, cam, spp, seed):
        """-> comps [9,H,W] (identical statements to Engine.frame), m2 [2,H,W]: per-pixel MEAN of the squared LOW / HIGH
        sample luminance (sample second moment; variance of the mean = (m2 - mean_lum^2) / (spp - 1))."""
        out = self.frame_raw_inst(cam, spp, E.C.launch_seed(seed))
        t = torch.stack([o.torch() for o in out[:9]])
        t = t.clone() if spp == 1 else t
        m2 = torch.stack([o.torch() for o in out[9:]])
        m2 = m2.clone() if spp == 1 else m2
        return (t * (1.0 / spp)).view(9, RES, RES), (m2 * (1.0 / spp)).view(2, RES, RES)

    def blocks_inst(self, cam, spp, seed, b=32):
        """Engine.blocks statements (float64 host sums of b-spp launches) + the tap. -> comps [9,H,W], m2 [2,H,W] numpy."""
        acc = None
        for k in range(spp // b):
            out = self.frame_raw_inst(cam, b, E.C.launch_seed(seed, k))
            t = torch.stack([o.torch().double() for o in out])
            acc = t if acc is None else acc + t
        acc = (acc / spp).view(11, RES, RES).cpu().numpy()
        return acc[:9], acc[9:]

    # ---------------------------------------------------------------- guide tap
    def _pack_prog_inst(self, scene, tab, ca, Bd, sub, Bqd=None):
        """engine_r111.Engine._pack_prog(with_centre=False) statements + the R1 tap."""
        rt = self.rt
        rt._bind(tab)
        ct = E.cam_split(ca)
        n = NPIX
        M = n * sub * sub
        lane = dr.arange(U, M)
        k = lane // n
        pix = lane % n
        ii, jj = pix // RES, pix % RES
        jx = (F(k % sub) + 0.5) / sub
        jy = (F(k // sub) + 0.5) / sub
        o, fwd, right, up, s = ct[0:3], ct[3:6], ct[6:9], ct[9:12], ct[12]
        x = (F(jj) + jx) * (2.0 / RES) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / RES)
        d = dr.normalize(mi.Vector3f(*[fwd[q] + s * x * right[q] + s * y * up[q] for q in range(3)]))
        ray = mi.Ray3f(mi.Point3f(o[0], o[1], o[2]), d)
        si = scene.ray_intersect(ray)
        ok = si.is_valid()
        sid = dr.select(ok, I32(rt.shape_id(si)), I32(-1))
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        one = dr.full(F, 1.0, M)
        cover = dr.zeros(F, 9 * n)
        dr.scatter_reduce(dr.ReduceOp.Add, cover, one, U(dr.maximum(sid, 0)) * n + pix, ok)
        bufs = [cover]
        for q in range(3):
            b_ = dr.zeros(F, n)
            dr.scatter_reduce(dr.ReduceOp.Add, b_, nn[q], pix, ok)
            bufs.append(b_)
        dep = dr.zeros(F, n)
        dr.scatter_reduce(dr.ReduceOp.Add, dep, si.t, pix, ok)
        cnt = dr.zeros(F, n)
        dr.scatter_reduce(dr.ReduceOp.Add, cnt, one, pix, ok)
        bufs += [dep, cnt]
        # ---- tap: the trace's vertex-1 statements (patch_bin of -ray.d, front-facing test), then the table lookup
        usid = rt.shape_id(si)
        pid, bn = rt.patch_bin(si, usid, -ray.d)
        wi = si.to_local(-ray.d)
        act = ok & (wi.z > 1e-6)
        i = (pid * NB + bn) * 3
        for tb in ((Bd,) if Bqd is None else (Bd, Bqd)):       # second table: the same lookup (one pass, no new rays)
            for c in range(3):
                r_ = dr.zeros(F, n)
                dr.scatter_reduce(dr.ReduceOp.Add, r_, dr.gather(F, tb, i + c, act), pix, act)
                bufs.append(r_)
        return bufs

    def readout(self, cam, sub=4, table=None, table_q=None):
        """-> guides dict (identical to Engine.guides) + 'R1' [3,H,W] (mean over sub-samples of table[pid, bin(view)]) and,
        with table_q, 'Rq' [3,H,W] from the same lookups in the same pass. table: Dr.Jit flat table (default self.Bd)."""
        two = table_q is not None
        key = ("pack_inst", sub, two)
        if key not in self._f:
            if two:
                self._f[key] = R.maybe_freeze(lambda scene, tab, ca, Bd, Bq: self._pack_prog_inst(scene, tab, ca, Bd, sub, Bq))
            else:
                self._f[key] = R.maybe_freeze(lambda scene, tab, ca, Bd: self._pack_prog_inst(scene, tab, ca, Bd, sub))
        rt = self.rt
        args = (rt.scene, rt.tabs(), E.cam_array(cam), self.Bd if table is None else table) + ((table_q,) if two else ())
        out = self._f[key](*args)
        dr.eval(out)
        ss = float(sub * sub)
        cover = out[0].torch().view(9, RES, RES) / ss
        cnt = out[5].torch().view(RES, RES)
        w = cnt.clamp(min=1.0)
        g = {"cover": cover, "normal": torch.stack([out[1 + q].torch().view(RES, RES) for q in range(3)]) / w,
             "depth": out[4].torch().view(RES, RES) / w, "valid_frac": cnt / ss, "pure": cover.amax(0) >= 1.0,
             "R1": torch.stack([out[6 + c].torch().view(RES, RES) for c in range(3)]) / ss}
        if two:
            g["Rq"] = torch.stack([out[9 + c].torch().view(RES, RES) for c in range(3)]) / ss
        return g

    # ---------------------------------------------------------------- transport update keeping its intermediates
    def set_state(self, geom, light, timing=None, keep_bq=False):
        """Engine.set_state statements; with keep_bq the source field and factors that respond() computes are kept and
        Bq = a . (c . s) is formed from them (model86.apply's first two statements): no second source / factor pass."""
        if not keep_bq:
            return super().set_state(geom, light, timing)
        rt = self.rt
        changed = self.state is None or self.state != (geom, light)
        moved, old = rt.set_geom(geom)
        rt.update_state(old, moved)
        rt.set_light(light)
        s = rt.source()
        B, f = rt.respond(s)
        self.B = B
        self.Bd = R.t2d(B.view(-1))
        with torch.no_grad():
            u = torch.einsum("nmcr,lnmc->lncr", f["c"], s)
            self.Bq = torch.einsum("ndcr,lncr->lndc", f["a"], u)[0].contiguous()
        self.Bqd = R.t2d(self.Bq.view(-1))
        if changed:
            self.revision += 1
        self.state = (geom, light)
        return moved

    # ---------------------------------------------------------------- Bq (diagnostic)
    @torch.no_grad()
    def bq_table(self):
        """Bq = a . (c . s): the first two statements of model86.apply on the current state (read-only replica)."""
        rt = self.rt
        s = rt.source()
        rt.gs.hit = rt.hit.long().view(rt.N, PT.S.K)
        rt.gs.dbin = rt.dbin.long().view(rt.N, PT.S.K)
        f = rt.model.factors(rt.gs)
        u = torch.einsum("nmcr,lnmc->lncr", f["c"], s)
        Bq = torch.einsum("ndcr,lncr->lndc", f["a"], u)[0].contiguous()
        return Bq, R.t2d(Bq.view(-1))
