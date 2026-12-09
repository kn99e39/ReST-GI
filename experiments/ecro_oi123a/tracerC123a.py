"""WL123A Stage C tracer: ONE additive sub-cell functional component on the existing ECRO output tables, realised as an oracle (exact
source, exact local transport), entered after the frozen Stage B outcome B_PARTIAL.

Candidate F (first-order sub-slot term): every ECRO output entry keeps its slot average L_base (the existing table) and gains a zero-mean
linear term in the slot's own sub-slot coordinates z in [0, 1]^D,

    L_F(z_r) = L_base + sum_d g_d (z_r,d - 1/2),     g_d = 12 E_slot[(z_d - 1/2) L(z)]   (least squares on the uniform slot measure:
                                                                                        the fully valid case; general case below),

  * object outgoing ("sender") table: D = 4 coordinates of the ECRO slot (level-1 cell x ECRO bin): the two cell parameters of the point
    and the two bin parameters (z, azimuth) of the outgoing direction in the cell frame, exactly the uniforms of the table probe
    (tracer_b.Ctx._cell_frame_and_sample / _dir_in_subbin at level 1, m 1);
  * room readout (25 cm patch): D = 2 coordinates (the patch's two edge parameters; tracer_b.Ctx._probe_start_rect at L = 1).
With rejection of invalid draws (WL119B validity rule: outer side of the true normal, the observer ray returns to the point) the
table probe samples u uniformly on the slot's VALID set V (a geometry-only subset of the box; the sphere's grazing ring is partially
valid). The fit is therefore the least-squares linear fit on V,

    L_F(z_r) = L_base,V + (z_r - mu_V)^T Sigma_V^-1 E_V[(u - mu_V) L(u)],

and the oracle estimate of L_F at a read r is the table probe with the weight w = 1 + (u - mu_V)^T Sigma_V^-1 (z_r - mu_V) on the drawn
sample u (E_V[w L] = L_F(z_r); E_V[w] = 1, so the ECRO average over V is untouched: no double counting). mu_V, Sigma_V are geometry-only
per-slot moments of V (slot_moments: jittered 12^4 grid per slot under the same validity rule; a fully valid slot takes the exact box
moments 1/2, I/12, i.e. w = 1 + 12 sum_d (u_d - 1/2)(z_r,d - 1/2)); for a dims subset D the marginal fit uses Sigma_V[D, D]^-1. A slot
with valid fraction < VMIN or min eigenvalue of Sigma_V[D, D] < EIG_MIN carries no term (w = 1; counted). The room patches are fully
valid (box moments). The read's coordinates are clamped to [0, 1] (reads below the cell-frame horizon map to ring 0 as in the ECRO
lookup). Source-linear (w is geometry only), read by the same consumers as the ECRO tables: class-2 camera reads, the room at the class-1
walk's first entry into the object (the walk continues from the re-drawn ray, weighted: intermediate transport), the class-1 room
readout. Non-negativity is not guaranteed by the form: slot_field() / rect_field() provide the draws for the non-negativity check
(object sender under both counting conventions: class 2 (probe events >= 2) and class 1 (the object's own delta run to a source
included); room readout with the F sender).

Variants of probe_reads_c: (name, cls, read, snd, fun, osel, rsel) as tracerB123a.probe_reads_sel plus fun = {'read': dims or None,
'snd': dims or None}: dims a tuple of coordinate indices with a gradient term (object (0, 1) spatial, (2, 3) angular; room (0, 1));
None or () = no functional term (then the variant is the Stage B / Stage A variant, identical random streams).
Nothing of tracer123a / tracerB123a / WL123 is modified (probe_reads_b and _walk_sb are re-implemented here with the weight hooks)."""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import tracerB123a as TBR  # noqa: E402
import tracer123 as T1  # noqa: E402

TA = TBR.TA
TB, C, mi, dr, LB = TBR.TB, TBR.C, TBR.mi, TBR.dr, TBR.LB
F, U, I32, B_ = TBR.F, TBR.U, TBR.I32, TBR.B_
Rng, scatter_add = T1.Rng, T1.scatter_add
MAXD = TBR.MAXD
TRIES_SND = TA.TRIES_SND
TWO_PI = 2 * math.pi
MOM_GRID = 12                 # jittered grid per dimension for the per-slot valid-set moments
MOM_SEED = 1239500000
VMIN = 0.05                   # a slot with a smaller valid fraction carries no term
EIG_MIN = 0.05 / 12           # ... or with a smaller min eigenvalue of Sigma_V[D, D] (box: 1/12)


def weight_np(u, r, dims):
    """numpy weight 1 + 12 sum_{d in dims} (u_d - 1/2)(r_d - 1/2); u, r [n, D]."""
    w = np.ones(len(u))
    for d in dims or ():
        w += 12.0 * (u[:, d] - 0.5) * (r[:, d] - 0.5)
    return w


def _w(uu, rr, dims):
    w = F(1.0)
    for d in dims or ():
        w = w + 12.0 * (uu[d] - 0.5) * (rr[d] - 0.5)
    return w


class Ctx(TBR.Ctx):
    FUN = None

    # ------------------------------------------------------------------------------------------------ sub-slot coordinates
    def obj_sub_coords(self, p, surf, w):
        """The four level-1 sub-slot coordinates (clamped to [0, 1]) of the object point p (lens face surf) and outgoing direction w, in the
        order of the table-probe uniforms u[0..3]."""
        cl = lambda x: dr.clamp(x, 0.0, 1.0)
        if self.obj_sphere:
            snp, snz = C.SPH_NPHI, C.SPH_NZ
            q = (p - self.SC) * (1.0 / C.R_SPH)
            fz = (q.y + 1.0) * 0.5 * snz; fp = (dr.atan2(q.z, q.x) + math.pi) * (snp / TWO_PI)
            c0 = fp - dr.clamp(dr.floor(fp), 0, snp - 1); c1 = fz - dr.clamp(dr.floor(fz), 0, snz - 1)
            cell = self.sphere_cell(p, 1)[0]
        else:
            nr, ns, nrim, nb = LB.grid(1)
            q = p - self.LCv
            ph0 = dr.atan2(q.z, q.x)
            top = dr.eq(surf, 0); rim = dr.eq(surf, 2)
            cc = dr.select(top, self.CTOP, self.CBOT); sg = dr.select(top, 1.0, -1.0)
            cos_t = dr.clamp(sg * (p.y - cc.y) / LB.R_CURV, -1.0, 1.0)
            fr = (1.0 - cos_t) / (1.0 - LB.COS_TMAX) * nr; fs = (ph0 + math.pi) * (ns / TWO_PI)
            fb = (q.y / LB.EDGE + 0.5) * nb; fj = (ph0 + math.pi) * (nrim / TWO_PI)
            cap0 = fr - dr.clamp(dr.floor(fr), 0, nr - 1); cap1 = fs - dr.clamp(dr.floor(fs), 0, ns - 1)
            rim0 = fb - dr.clamp(dr.floor(fb), 0, nb - 1); rim1 = fj - dr.clamp(dr.floor(fj), 0, nrim - 1)
            c0 = dr.select(rim, rim0, cap0); c1 = dr.select(rim, rim1, cap1)
            cell = self.lens_cell(p, surf, 1)[0]
        t, bv, n = self._cell_frame(cell, 1)
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
        fz2 = z * C.NZ; fp2 = (dr.atan2(y, x) + math.pi) * (C.NPHI / TWO_PI)
        c2 = fz2 - dr.clamp(dr.floor(fz2), 0, C.NZ - 1); c3 = fp2 - dr.clamp(dr.floor(fp2), 0, C.NPHI - 1)
        return [cl(c0), cl(c1), cl(c2), cl(c3)]

    def rect_sub_coords(self, P, PID):
        """The two 25 cm patch coordinates (clamped to [0, 1]) of the rectangle point P (patch PID), in the order of the S1 uniforms."""
        pid = U(dr.maximum(PID, 0))
        g = lambda k: dr.gather(F, self.PTB, pid * TB.PTS + k)
        o = mi.Point3f(g(0), g(1), g(2)); e1 = mi.Vector3f(g(3), g(4), g(5)); e2 = mi.Vector3f(g(6), g(7), g(8))
        a = dr.dot(P - o, e1) / dr.squared_norm(e1); b = dr.dot(P - o, e2) / dr.squared_norm(e2)
        return [dr.clamp(a, 0.0, 1.0), dr.clamp(b, 0.0, 1.0)]

    # ------------------------------------------------------------------------------------------------ valid-set moments
    def _valid_draw(self, P, W, S, uu):
        """The class-2 read / entry re-draw validity rule of table-probe draws uu at level 1, m 1 (Dr.Jit bool)."""
        assert self.OSEL is None
        ps, nn, wd = self._probe_start_obj(P, W, S, 1, 1, 'SA', uu)
        ok = dr.dot(wd, nn) > 1e-3
        si = self.scene.ray_intersect(mi.Ray3f(ps + wd * 2e-3, -wd), ok)
        ok &= si.is_valid() & dr.eq(si.shape, self.obj) & (dr.norm(si.p - ps) < 1e-3)
        return ok, ps, wd

    def slot_moments(self, grid=MOM_GRID, seed=MOM_SEED, chunk=1 << 22):
        """Per level-1 ECRO slot: valid fraction vf, mean mu [4] and covariance Sigma [4, 4] of the table-probe uniforms on the valid set
        (jittered grid^4 per slot; a fully valid slot gets the exact box moments). numpy float64."""
        pc, sf, wc = self.slot_centres()
        ns = len(pc); per = grid ** 4
        idx4 = np.stack(np.unravel_index(np.arange(per), (grid,) * 4), 1).astype(np.float64)
        cnt = np.zeros(ns); s1 = np.zeros((ns, 4)); s2 = np.zeros((ns, 4, 4))
        spc = max(1, chunk // per)
        for s0 in range(0, ns, spc):
            ss = np.arange(s0, min(ns, s0 + spc)); n = len(ss) * per
            rng = Rng(seed + s0, n)
            jit = np.stack([np.asarray(rng.next_1d(), np.float64) for _ in range(4)], 1)
            u = ((np.tile(idx4, (len(ss), 1)) + jit) / grid).astype(np.float32)
            s = np.repeat(ss, per)
            P = mi.Point3f(*[F(np.ascontiguousarray(pc[s, k], np.float32)) for k in range(3)])
            W = mi.Vector3f(*[F(np.ascontiguousarray(wc[s, k], np.float32)) for k in range(3)])
            ok, _, _ = self._valid_draw(P, W, U(sf[s]), [F(np.ascontiguousarray(u[:, d])) for d in range(4)])
            okh = np.asarray(ok, bool); uv = u[okh].astype(np.float64); sv = s[okh] - s0
            m = len(ss)
            cnt[ss] += np.bincount(sv, minlength=m)
            s1[ss] += np.stack([np.bincount(sv, uv[:, d], minlength=m) for d in range(4)], 1)
            s2[ss] += np.stack([np.stack([np.bincount(sv, uv[:, d] * uv[:, e], minlength=m) for e in range(4)], 1) for d in range(4)], 1)
            del P, W, ok, rng
        vf = cnt / per
        mu = s1 / np.maximum(cnt, 1)[:, None]
        sig = s2 / np.maximum(cnt, 1)[:, None, None] - mu[:, :, None] * mu[:, None, :]
        full = cnt == per
        mu[full] = 0.5; sig[full] = np.eye(4) / 12.0
        return {'vf': vf, 'mu': mu, 'sig': sig, 'full': full, 'grid': grid, 'seed': seed}

    @staticmethod
    def moment_inverse(mom, dims):
        """[ns, 4, 4] matrix A with A[D, D] = Sigma_V[D, D]^-1 (0 elsewhere; 0 for slots without a term) and the per-slot on flag."""
        ns = len(mom['vf']); D = list(dims); A = np.zeros((ns, 4, 4))
        sub = mom['sig'][:, D][:, :, D]
        eig = np.linalg.eigvalsh(sub).min(1)
        on = (mom['vf'] >= VMIN) & (eig >= EIG_MIN)
        inv = np.zeros_like(sub); inv[on] = np.linalg.inv(sub[on])
        A[np.ix_(np.arange(ns), D, D)] = inv
        return A, on

    def ensure_moments(self):
        if getattr(self, '_mom', None) is None:
            self._mom = self.slot_moments()
            self._MU = F(np.ascontiguousarray(self._mom['mu'].ravel(), np.float32)); self._A = {}; self._on = {}
        return self._mom

    def _w_obj(self, uu, rr, sl, dims):
        """Valid-set weight 1 + (u - mu_V)^T A_D (r - mu_V) of the slot sl (Dr.Jit)."""
        mom = self.ensure_moments()
        if dims not in self._A:
            A, on = self.moment_inverse(mom, dims)
            self._A[dims] = F(np.ascontiguousarray(A.ravel(), np.float32)); self._on[dims] = on
        A = self._A[dims]
        mu = [dr.gather(F, self._MU, sl * 4 + d) for d in range(4)]
        w = F(1.0)
        for d in dims:
            for e in dims:
                w = w + (uu[d] - mu[d]) * dr.gather(F, A, sl * 16 + d * 4 + e) * (rr[e] - mu[e])
        return w

    # ------------------------------------------------------------------------------------------------ weighted sender re-draw
    def _redraw_entry_w(self, si, d, active, rs, dims):
        """tracer123a.Ctx._redraw_entry (identical random-number consumption) returning also the weight of the accepted draw."""
        mode, lev, m = self.SND
        assert not dims or self.SND == ('SA', 1, 1)
        surf = self.lens_face(si) if self.obj_lens else U(0)
        rr = self.obj_sub_coords(si.p, surf, -d) if dims else None
        sl = self.slot(si.p, surf, -d, 1, 1) if dims else None
        got = B_(False); ps_s = mi.Point3f(0.0); wd_s = mi.Vector3f(0.0, 0.0, 1.0); w_s = F(1.0)
        for _ in range(TRIES_SND):
            uu = [rs.next_1d() for _ in range(4)]
            need = active & ~got
            ps, nn, wd = self._probe_start_obj(si.p, -d, surf, lev, m, mode, uu)
            ok = need & (dr.dot(wd, nn) > 1e-3)
            sh = self.scene.ray_intersect(mi.Ray3f(ps + wd * 2e-3, -wd), ok)
            ok &= self.on_object(sh) & (dr.norm(sh.p - ps) < 1e-3)
            ps_s = dr.select(ok, ps, ps_s); wd_s = dr.select(ok, wd, wd_s); got |= ok
            if dims:
                w_s = dr.select(ok, self._w_obj(uu, rr, sl, dims), w_s)
            rs.schedule_state(); dr.schedule(ps_s, wd_s, got, w_s); dr.eval()
            if not dr.any(active & ~got):
                break
        return mi.Ray3f(ps_s + wd_s * 2e-3, -wd_s), got, w_s

    def _walk_sb(self, sampler, ray, thr, st, on_contrib, on_exit, G, out, rs, active=None, set_lobe=False, stats=None):
        """tracer123b.Ctx._walk_sb for the exact incident field (G None) with out None / 'snd'; with self.FUN['snd'] dims the accepted
        re-draw's weight multiplies the walk throughput from the entry on."""
        assert G is None
        dims = (self.FUN or {}).get('snd') if out == 'snd' else None
        active = B_(True) if active is None else B_(active)
        scene = self.scene; ctx = mi.BSDFContext()
        prev_on = B_(False); entered = B_(False)
        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
            on_now = self.on_object(si)
            ent = active & on_now & ~prev_on & ~entered
            if out == 'snd' and dr.any(ent):
                ray2, ok2, w2 = self._redraw_entry_w(si, ray.d, ent, rs, dims)
                if stats is not None:
                    stats['entries'] += int(np.asarray(ent, bool).sum()); stats['exhausted'] += int(np.asarray(ent & ~ok2, bool).sum())
                active &= ~(ent & ~ok2)
                ray = mi.Ray3f(dr.select(ent, ray2.o, ray.o), dr.select(ent, ray2.d, ray.d))
                if dims:
                    thr = dr.select(ent & ok2, thr * w2, thr)
                si = scene.ray_intersect(ray, active)
                on_now = self.on_object(si)
            entered |= ent
            em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
            ds = mi.DirectionSample3f(scene, si, st['prev_si'])
            pdf_l = scene.pdf_emitter_direction(st['prev_si'], ds, ~st['prev_delta'] & ~st['first'])
            w_b = dr.select(st['prev_delta'] | st['first'], 1.0, st['prev_pdf'] / dr.maximum(st['prev_pdf'] + pdf_l, 1e-30))
            on_contrib(thr * em.eval(si, hit_em) * w_b, st['prev_delta'], st, hit_em & ~st['first'], True)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            on_obj = dr.eq(si.shape, self.obj) & self.obj_diel
            merge1 = is_delta & on_obj & st['prev_obj_delta']
            st['ev1'] = dr.select(active & ~merge1, st['ev1'] + 1, st['ev1'])
            st['dmed'] = st['dmed'] | (active & on_obj)
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            fv, pdf_b = bsdf.eval_pdf(ctx, si, si.to_local(dsn.d), act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            on_contrib(thr * fv * emw * w_l, B_(False), st, act_nee & (dsn.pdf > 0), False)
            bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
            if depth == 0 and set_lobe:
                st['lobe'] = dr.select((bs.wo.z * si.wi.z) > 0, U(0), U(1))
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw; active &= dr.any(dr.neq(bw, 0.0))
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj
            prev_on = on_now
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, prev_on, entered, st['ev1'], st['dmed'], st['prev_si'], st['prev_pdf'], st['prev_delta'],
                        st['first'], st['prev_obj_delta'], *([st['lobe']] if 'lobe' in st else []))
            dr.eval()
            if not dr.any(active):
                break

    # ------------------------------------------------------------------------------------------------ probes
    def probe_reads_b(self, reads, variants, seed, G, K=1, rounds=8, tries=8, chunk_reads=1 << 17):
        """tracer123b.Ctx.probe_reads_b restricted to the exact incident field (inp None; out None / 'snd'), identical candidate / walk /
        re-draw streams; with self.FUN['read'] dims the accepted candidate's weight (class 2: object sub-slot coordinates of the read;
        class 1: the read's patch coordinates) multiplies the probe throughput."""
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        spp = reads.get('spp', 1)
        nl = int(reads['launch'].max()) + 1 if len(reads['pix']) else 1
        out_all = {}
        for (name, level, m, mode, cls, inp, outm) in variants:
            assert inp is None and outm in (None, 'snd')
            rdims = (self.FUN or {}).get('read')
            if rdims:
                assert (cls == 2 and mode == 'SA' and level == 1 and m == 1) or (cls == 1 and mode == 'S1' and level == 1)
            img = np.zeros((n_pix * 2, 3), np.float64); blk = np.zeros((nl * nblk * 2, 3), np.float64); exhausted = 0.0; nsel = 0
            stats = {'entries': 0, 'exhausted': 0}
            sel_all = np.nonzero(reads['cls'] == cls)[0]
            for c0 in range(0, len(sel_all), chunk_reads):
                ridx = sel_all[c0:c0 + chunk_reads]; n = len(ridx); nk = n * K
                g = lambda a: np.ascontiguousarray(np.repeat(reads[a][ridx], K, axis=0))
                P0 = mi.Point3f(*[F(g('p')[:, k]) for k in range(3)]); W0 = mi.Vector3f(*[F(g('w')[:, k]) for k in range(3)])
                S0 = U(g('surf').astype(np.uint32)); PID = I32(g('pid').astype(np.int32))
                chosen_p = np.zeros((nk, 3), np.float32); chosen_w = np.zeros((nk, 3), np.float32); okk = np.zeros(nk, bool)
                chosen_wt = np.ones(nk, np.float64)
                for rd in range(rounds):
                    todo = np.nonzero(~okk)[0]
                    if len(todo) == 0:
                        break
                    rng = Rng(seed * 7919 + (c0 // chunk_reads) * 131 + rd * 17, nk * tries)
                    u = [rng.next_1d() for _ in range(4)]
                    lane_sel = U((todo[:, None] * tries + np.arange(tries)[None]).ravel().astype(np.uint32))
                    uu = [dr.gather(F, x, lane_sel) for x in u]
                    rep = U(np.repeat(todo, tries).astype(np.uint32))
                    Pr, Wr, Sr, PIDr = dr.gather(mi.Point3f, P0, rep), dr.gather(mi.Vector3f, W0, rep), dr.gather(U, S0, rep), dr.gather(I32, PID, rep)
                    if cls == 2:
                        ps, nn, wd = self._probe_start_obj(Pr, Wr, Sr, level, m, mode, uu)
                        ok = dr.dot(wd, nn) > 1e-3
                        si = self.scene.ray_intersect(mi.Ray3f(ps + wd * 2e-3, -wd), ok)
                        ok &= si.is_valid() & dr.eq(si.shape, self.obj) & (dr.norm(si.p - ps) < 1e-3)
                        wt = self._w_obj(uu, self.obj_sub_coords(Pr, Sr, Wr), self.slot(Pr, Sr, Wr, 1, 1), rdims) if rdims else F(1.0)
                    else:
                        ps, nn = self._probe_start_rect(Pr, PIDr, level, mode, uu)
                        wd = nn
                        ok = B_(True) & (PIDr >= 0)
                        wt = _w(uu, self.rect_sub_coords(Pr, PIDr), rdims) if rdims else F(1.0)
                    wt = wt + F(0.0) * uu[0]                          # lane-sized also without a functional term
                    dr.eval(ok, ps, wd, nn, wt); dr.sync_thread()
                    okh = np.asarray(ok, bool).reshape(len(todo), tries)
                    first = np.where(okh.any(1), okh.argmax(1), -1)
                    got = first >= 0
                    li = (np.nonzero(got)[0] * tries + first[got])
                    for arr, v in ((chosen_p, ps), (chosen_w, wd if cls == 2 else nn)):
                        arr[todo[got]] = np.stack([np.asarray(v.x)[li], np.asarray(v.y)[li], np.asarray(v.z)[li]], 1)
                    chosen_wt[todo[got]] = np.asarray(wt, np.float64)[li]
                    okk[todo[got]] = True
                    del rng, u, uu, Pr, Wr, Sr, PIDr, ps, nn, wd, ok, wt
                exhausted += float((~okk).sum()); nsel += nk
                sampler = Rng(seed * 7919 + 50021 + (c0 // chunk_reads) * 131, nk)
                rs = Rng(seed * 7919 + 90011 + (c0 // chunk_reads) * 131, nk)       # entry re-draw stream ('snd' only)
                pp = mi.Point3f(*[F(chosen_p[:, k]) for k in range(3)]); ww = mi.Vector3f(*[F(chosen_w[:, k]) for k in range(3)])
                act = B_(okk)
                pixv = U(g('pix').astype(np.uint32)); lav = U(g('launch').astype(np.uint32))
                bidx = (pixv // res // bs_) * nb_side + (pixv % res) // bs_
                tw = (g('thr').astype(np.float64) / K) * (chosen_wt[:, None] if rdims else 1.0)
                thr = mi.Color3f(*[F(np.ascontiguousarray(tw[:, k], np.float32)) for k in range(3)])
                bufi = dr.zeros(F, n_pix * 2 * 3); bufb = dr.zeros(F, nl * nblk * 2 * 3); dr.eval(bufi, bufb)
                if cls == 2:
                    st = self.init_state(nk); st['lobe'] = U(0)
                else:
                    st = self.init_state(nk, ev_start=1, first=False, prev_delta=True); st['lobe'] = U(0)

                def put(v, mm):
                    s1 = pixv * 2 + st['lobe']; s2 = (lav * nblk + bidx) * 2 + st['lobe']
                    scatter_add(bufi, [(thr[c] * v[c], s1 * 3 + c, mm) for c in range(3)])
                    scatter_add(bufb, [(thr[c] * v[c], s2 * 3 + c, mm) for c in range(3)])

                def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                    mm = mask & (st_['ev1'] >= 2)
                    put(dr.select(mm, val, 0.0), mm)

                def ox(val, mask):
                    put(dr.select(mask, val, 0.0), mask)
                if cls == 2:
                    ray0 = mi.Ray3f(pp + ww * 2e-3, -ww)
                    self._walk_probe(sampler, ray0, st, oc, active=act)
                else:
                    fr = mi.Frame3f(ww)
                    wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                    si0 = dr.zeros(mi.SurfaceInteraction3f, nk); si0.p = pp; si0.n = ww
                    alb = self._albedo_of_patch(U(dr.maximum(I32(g('pid').astype(np.int32)), 0)))
                    st['prev_si'] = si0
                    ray0 = mi.Ray3f(pp + ww * 1e-4, fr.to_world(wl)); thr0 = mi.Spectrum(alb)
                    if outm is None:
                        self._walk_from(sampler, ray0, thr0, st, oc, active=act)
                    else:
                        self._walk_sb(sampler, ray0, thr0, st, oc, ox, None, outm, rs, active=act, stats=stats)
                img += np.array(bufi, np.float64).reshape(-1, 3); blk += np.array(bufb, np.float64).reshape(-1, 3)
                del bufi, bufb, sampler, rs, st, pp, ww, act, thr, P0, W0, S0, PID
            out_all[name] = {'img': (img / spp).reshape(res, res, 2, 3), 'blk': (blk / spp).reshape(nl, nblk, 2, 3),
                             'exhausted': exhausted / max(nsel, 1), 'n': int(nsel), 'entries': stats['entries'],
                             'entry_exhausted': stats['exhausted']}
        return out_all

    def probe_reads_c(self, reads, variants, seed, K=1, chunk_reads=1 << 17):
        """variants: (name, cls, read, snd, fun, osel, rsel); see the module docstring."""
        out = {}
        for name, cls, read, snd, fun, osel, rsel in variants:
            self.FUN = {k: tuple(v) for k, v in (fun or {}).items() if v}
            try:
                out.update(self.probe_reads_sel(reads, [(name, cls, read, snd, osel, rsel)], seed, K=K, chunk_reads=chunk_reads))
            finally:
                self.FUN = None
        return out

    # ------------------------------------------------------------------------------------------------ non-negativity check input
    def slot_centres(self):
        """Per level-1 ECRO slot: a point inside its cell, the cell's face and the bin-centre outgoing direction (numpy)."""
        nc = self.n_cells(1)
        Fr = np.asarray(self._frame_table(1), np.float64).reshape(-1, 3, 3)
        if self.obj_sphere:
            pc = np.asarray(self.L.SC, np.float64)[None] + C.R_SPH * Fr[:, 2]; sf = np.zeros(nc, np.uint32)
        else:
            P = LB.patches(self.L.LC, 1)
            pc = np.array([q['c'] for q in P]); sf = np.array([q['surf'] for q in P], np.uint32)
        zb, pb = np.divmod(np.arange(C.NB), C.NPHI)
        z = (zb + 0.5) / C.NZ; ph = (pb + 0.5) * (TWO_PI / C.NPHI) - math.pi; r = np.sqrt(1 - z * z)
        loc = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
        wdir = np.einsum('bj,cji->cbi', loc, Fr)
        return np.repeat(pc, C.NB, 0), np.repeat(sf, C.NB), wdir.reshape(-1, 3)

    def slot_field(self, n_per, seed, chunk=1 << 20):
        """Table-probe samples of every level-1 ECRO slot of the object: n_per draws per slot (uniforms u, one try each; validity = the
        class-2 read / entry re-draw rule), each scored by one exact HIGH walk under both counting conventions: 'value' class 2 (probe
        events >= 2, the object's own delta run to a source excluded) and 'value_c1' class 1 (every contribution after the object vertex:
        the sender read at a class-1 entry). Returns slot [N], u [N, 4], valid [N], value / value_c1 [N, 3] (radiance per unit
        throughput), in_slot [N] (descriptive: the draw maps back to its slot)."""
        pc, sf, wc = self.slot_centres()
        ns = len(pc); N = ns * n_per
        slot = np.repeat(np.arange(ns), n_per)
        out_u = np.zeros((N, 4), np.float32); out_ok = np.zeros(N, bool); out_in = np.zeros(N, bool)
        out_v = np.zeros((N, 3), np.float64); out_v1 = np.zeros((N, 3), np.float64)
        for c0 in range(0, N, chunk):
            idx = np.arange(c0, min(N, c0 + chunk)); n = len(idx); s = slot[idx]
            rng = Rng(seed * 7919 + c0 // chunk, n)
            uu = [rng.next_1d() for _ in range(4)]
            P = mi.Point3f(*[F(np.ascontiguousarray(pc[s, k], np.float32)) for k in range(3)])
            W = mi.Vector3f(*[F(np.ascontiguousarray(wc[s, k], np.float32)) for k in range(3)])
            S = U(sf[s])
            ok, ps, wd = self._valid_draw(P, W, S, uu)
            chk = np.asarray(self.slot(ps, S, wd, 1, 1), np.int64)
            buf = dr.zeros(F, n * 3); buf1 = dr.zeros(F, n * 3); dr.eval(buf, buf1)
            st = self.init_state(n); st['lobe'] = U(0)
            lane = dr.arange(U, n)
            sampler = Rng(seed * 7919 + 50021 + c0 // chunk, n)

            def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                mm = mask & (st_['ev1'] >= 2); m1 = mask & (st_['ev1'] >= 1)
                scatter_add(buf, [(dr.select(mm, val[c], 0.0), lane * 3 + c, mm) for c in range(3)])
                scatter_add(buf1, [(dr.select(m1, val[c], 0.0), lane * 3 + c, m1) for c in range(3)])
            self._walk_probe(sampler, mi.Ray3f(ps + wd * 2e-3, -wd), st, oc, active=ok)
            okn = np.asarray(ok, bool)
            out_u[idx] = np.stack([np.asarray(x, np.float32) for x in uu], 1); out_ok[idx] = okn; out_in[idx] = okn & (chk == s)
            out_v[idx] = np.where(okn[:, None], np.array(buf, np.float64).reshape(-1, 3), 0.0)
            out_v1[idx] = np.where(okn[:, None], np.array(buf1, np.float64).reshape(-1, 3), 0.0)
            del rng, uu, P, W, S, ps, wd, ok, buf, buf1, st, sampler
        return {'slot': slot, 'u': out_u, 'valid': out_ok, 'value': out_v, 'value_c1': out_v1, 'in_slot': out_in, 'n_slots': ns}

    def rect_field(self, n_per, seed, chunk=1 << 20):
        """Class-1 readout samples of every room rectangle patch (PID 0 .. NRECT - 1, level 1): n_per uniform points per patch, each scored
        by one class-1 readout walk (albedo x cosine gather, R1 events >= 2) with the candidate's sender (ECRO SA1m1 + the valid-set term
        on dims 0..3), i.e. the field the F arm's room readout reads. Returns slot [N] (= PID), u [N, 2], valid [N], value [N, 3]."""
        assert self.SND == ('SA', 1, 1)
        ns = int(self.L.NRECT); N = ns * n_per
        slot = np.repeat(np.arange(ns), n_per)
        out_u = np.zeros((N, 2), np.float32); out_v = np.zeros((N, 3), np.float64)
        T = np.asarray(self.L.ptb(), np.float64)
        ctr = T[:, 0:3] + 0.5 * T[:, 3:6] + 0.5 * T[:, 6:9]
        self.FUN = {'snd': (0, 1, 2, 3)}
        try:
            for c0 in range(0, N, chunk):
                idx = np.arange(c0, min(N, c0 + chunk)); n = len(idx); s = slot[idx]
                rng = Rng(seed * 7919 + c0 // chunk, n)
                uu = [rng.next_1d() for _ in range(2)]
                P = mi.Point3f(*[F(np.ascontiguousarray(ctr[s, k], np.float32)) for k in range(3)])
                PID = I32(s.astype(np.int32))
                pp, nn = self._probe_start_rect(P, PID, 1, 'S1', uu)
                buf = dr.zeros(F, n * 3); dr.eval(buf)
                st = self.init_state(n, ev_start=1, first=False, prev_delta=True); st['lobe'] = U(0)
                lane = dr.arange(U, n)
                sampler = Rng(seed * 7919 + 50021 + c0 // chunk, n); rs = Rng(seed * 7919 + 90011 + c0 // chunk, n)

                def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                    mm = mask & (st_['ev1'] >= 2)
                    scatter_add(buf, [(dr.select(mm, val[c], 0.0), lane * 3 + c, mm) for c in range(3)])

                def ox(val, mask):
                    scatter_add(buf, [(dr.select(mask, val[c], 0.0), lane * 3 + c, mask) for c in range(3)])
                fr = mi.Frame3f(nn)
                wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                si0 = dr.zeros(mi.SurfaceInteraction3f, n); si0.p = pp; si0.n = nn
                st['prev_si'] = si0
                thr0 = mi.Spectrum(self._albedo_of_patch(U(s.astype(np.uint32))))
                self._walk_sb(sampler, mi.Ray3f(pp + nn * 1e-4, fr.to_world(wl)), thr0, st, oc, ox, None, 'snd', rs)
                out_u[idx] = np.stack([np.asarray(x, np.float32) for x in uu], 1)
                out_v[idx] = np.array(buf, np.float64).reshape(-1, 3)
                del rng, uu, P, PID, pp, nn, buf, st, sampler, rs
        finally:
            self.FUN = None
        return {'slot': slot, 'u': out_u, 'valid': np.ones(N, bool), 'value': out_v, 'n_slots': ns}


def lin_fit(slot, u, valid, y, ns, mu, A):
    """Per-slot L_base (mean over valid draws) and g = A c, c_d = mean_V[(u_d - mu_d) y] (the arm's estimator; A = Sigma_V^-1 on the
    term's dims, 0 elsewhere / for slots without a term). Returns base [ns], g [ns, D], cnt [ns]."""
    m = valid
    cnt = np.bincount(slot[m], minlength=ns).astype(np.float64)
    base = np.bincount(slot[m], y[m], minlength=ns) / np.maximum(cnt, 1)
    D = u.shape[1]
    du = u[m].astype(np.float64) - mu[slot[m]]
    c = np.stack([np.bincount(slot[m], du[:, d] * y[m], minlength=ns) for d in range(D)], 1) / np.maximum(cnt, 1)[:, None]
    return base, np.einsum('sde,se->sd', A, c), cnt


def lf_at(base, g, mu, slot, u):
    return base[slot] + np.sum((u.astype(np.float64) - mu[slot]) * g[slot], 1)


def perm_within(slot, valid, seed=12345):
    """Index map permuting the valid draws within each slot (invalid draws fixed)."""
    vi = np.nonzero(valid)[0]
    rng = np.random.default_rng(seed)
    order = vi[np.lexsort((rng.random(len(vi)), slot[vi]))]
    pm = np.arange(len(slot)); pm[vi] = order
    return pm


def nonneg_part(slot, u, valid, y, ns, mu, A, per):
    """Negative / absolute integrals of L_F over the slots' valid sets (box measure: sum over valid draws / draws per slot), with the
    coefficients from the draws, and the same with the values permuted among the valid draws of each slot (noise floor)."""
    base, g, cnt = lin_fit(slot, u, valid, y, ns, mu, A)
    lf = lf_at(base, g, mu, slot[valid], u[valid])
    pm = perm_within(slot, valid)
    yp = y[pm]
    bp, gp, _ = lin_fit(slot, u, valid, yp, ns, mu, A)
    lfp = lf_at(bp, gp, mu, slot[valid], u[valid])
    neg = np.maximum(-lf, 0).sum() / per; ab = np.abs(lf).sum() / per
    negp = np.maximum(-lfp, 0).sum() / per; abp = np.abs(lfp).sum() / per
    neg_slots = np.bincount(slot[valid], (lf < 0).astype(float), minlength=ns) > 0
    return {'neg_sum': float(neg), 'abs_sum': float(ab), 'floor_neg_sum': float(negp), 'floor_abs_sum': float(abp),
            'neg_integral_frac': float(neg / max(ab, 1e-30)), 'noise_floor_neg_integral_frac': float(negp / max(abp, 1e-30)),
            'slots_with_negative_draw': int(neg_slots.sum()), 'base_energy': float(base.sum())}


def nonneg_summary(sf, rf, mom):
    """Non-negativity input of candidate F (luminance = RGB mean): object sender (dims 0..3, valid-set moments) under the class-2 and the
    class-1 counting conventions, and the room readout (dims 0, 1, box moments)."""
    ns, per = sf['n_slots'], len(sf['slot']) // sf['n_slots']
    A, on = Ctx.moment_inverse(mom, (0, 1, 2, 3))
    out = {'n_slots': int(ns), 'draws_per_slot': int(per), 'valid_frac': float(sf['valid'].mean()),
           'in_slot_frac_of_valid': float(sf['in_slot'].sum() / max(sf['valid'].sum(), 1)),
           'moments': {'partially_valid_slots': int((~mom['full']).sum()), 'slots_without_term': int((~on).sum()),
                       'min_valid_frac': float(mom['vf'].min()), 'grid': mom['grid']}}
    for k, key in (('obj_c2', 'value'), ('obj_c1', 'value_c1')):
        out[k] = nonneg_part(sf['slot'], sf['u'], sf['valid'], sf[key].mean(1), ns, mom['mu'], A, per)
    nr, pr = rf['n_slots'], len(rf['slot']) // rf['n_slots']
    out['room'] = nonneg_part(rf['slot'], rf['u'], rf['valid'], rf['value'].mean(1), nr, np.full((nr, 2), 0.5),
                              np.repeat((12.0 * np.eye(2))[None], nr, 0), pr)
    out['room']['n_patches'] = int(nr); out['room']['draws_per_patch'] = int(pr)
    return out
