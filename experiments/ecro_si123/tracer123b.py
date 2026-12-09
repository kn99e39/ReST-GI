"""WL123 (ECRO source information preservation) Stage B tracer. It subclasses the unchanged Stage A tracer (tracer123.Ctx) and adds:

  * the candidate input encoding 'direct sub-bin' (cd16): the object's reflected incident field G_R stays at the ECRO encoding (level 1,
    m 1) and only the direct-source part G_S is kept at m = 16 angular sub-bins per ECRO bin (level 1). Both parts stay linear in the
    source; the walk reads G_R and G_S each at its own encoding (_walk_sb);
  * source_tables(): the practical direct-source tables from the existing ECRO source recipe (npts uniform points per level-1 object
    cell, nls light samples per point, next-event estimation with visibility), binned from ONE sample set under every encoding (the
    candidate uses the same rays as the ECRO encoding; no ray budget increase); G_S = the cell-averaged sum / W (W = the slot measure of
    the Stage A incident tables, geometry only);
  * exit_faces(): the lens face of EXC chain exits (tracer_b.chain_chunks, unchanged) from one back-intersection in this scene;
  * output arms of the binned-input walk for class-1 (stationary-rectangle) probes, both applied at the walk's FIRST entry into the object
    from outside (the place where, in the ECRO chain, the room reads the object's outgoing table):
      'snd' the object's outgoing sender table at (level 1, m 1) estimated by re-drawing the entry as a table probe (uniform point in the
            level-1 cell, direction uniform in solid angle in the ECRO bin of the outgoing direction, the WL119B validity rule; up to
            TRIES_SND draws, an exhausted lane scores 0) and continuing the exact walk from it;
      'fit' the fitted sender table T1 = EXC (G_R + G_S) read at the entry's slot (lane ends), with EXC the operator of one finite chain
            realisation (the existing ECRO EXC mechanism, built in jobs123b); class-2 reads score T2 = EXC G_R at the read's SA-start slot
            (class-2 HIGH excludes G_S: the read's own delta run is probe event 1);
  * probe_reads_b(): tracer123.Ctx.probe_reads_in with variants (name, level, m, mode, cls, inp, out), out None / 'snd' / 'fit'.
Nothing of WL119A / WL119B / WL123 Stage A is modified."""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer123 as T1  # noqa: E402

TB, C = T1.TB, T1.C
mi, dr = T1.mi, T1.dr
F, U, I32, B_ = T1.F, T1.U, T1.I32, T1.B_
Rng, scatter_add = T1.Rng, T1.scatter_add
MAXD = T1.MAXD
TRIES_SND = 16
ENC_B = {'c1': (1, 1), 'c16': (1, 16)}                 # the encodings of the practical source tables (from one sample set)


class Ctx(T1.Ctx):

    # ------------------------------------------------------------------------------------------------ practical source tables
    def source_tables(self, npts, nls, seed, W, encs=ENC_B):
        """Direct-source tables of the existing ECRO source recipe (see the module docstring). W: {enc: slot measure [ncell, 64 m]}.
        Returns {enc: G_S [ncell, 64 m, 3] float32}."""
        nc = self.n_cells(1); n = nc * npts * nls
        rp = Rng(seed * 7919 + 11, nc * npts); u = rp.next_2d()
        cellp = dr.arange(U, nc * npts) // npts
        pP, nP, _ = self._cell_point(cellp, 1, u.x, u.y)
        lane = dr.arange(U, n); pt = lane // nls; cell = pt // npts
        p = dr.gather(mi.Point3f, pP, pt); nn = dr.gather(mi.Vector3f, nP, pt)
        surf = self._surf_of_cell(cell, 1)
        rl = Rng(seed * 7919 + 13, n)
        si0 = dr.zeros(mi.SurfaceInteraction3f, n); si0.p = p; si0.n = nn; si0.sh_frame = mi.Frame3f(nn); si0.wi = mi.Vector3f(0, 0, 1)
        dsn, emw = self.scene.sample_emitter_direction(si0, rl.next_2d(), True, B_(True))
        cl = dr.dot(dsn.d, nn); ok = (cl > 1e-6) & (dsn.pdf > 0)
        e_s = dr.select(ok, emw * cl, 0.0)
        out = {}
        for e, (l, m) in encs.items():
            assert l == 1
            ns_ = nc * C.NB * m
            b = dr.zeros(F, ns_ * 3); dr.eval(b)
            sl = self.slot(p, surf, dsn.d, 1, m)
            scatter_add(b, [(e_s[c], sl * 3 + c, ok) for c in range(3)])
            num = np.array(b, np.float64).reshape(-1, 3) / (npts * nls)
            Wf = np.asarray(W[e], np.float64).reshape(-1); okw = Wf > 0
            out[e] = np.where(okw[:, None], num / np.where(okw, Wf, 1)[:, None], 0.0).reshape(nc, C.NB * m, 3).astype(np.float32)
            del b
        return out

    # ------------------------------------------------------------------------------------------------ EXC chain helpers
    def exit_slots(self, xe, we, ms=(1, 16), chunk=1 << 22):
        """Input slots (level 1, m in ms) of chain exits (xe on the object, outgoing direction we): the lens face from one back-intersection
        (ray from outside along -we onto xe). Returns ({m: int64 [n]}, hit-check fraction)."""
        n = len(xe); out = {m: np.zeros(n, np.int64) for m in ms}; okc = 0
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            p = mi.Point3f(*[F(np.ascontiguousarray(xe[i:j, k], np.float32)) for k in range(3)])
            w = mi.Vector3f(*[F(np.ascontiguousarray(we[i:j, k], np.float32)) for k in range(3)])
            if self.obj_lens:
                si = self.scene.ray_intersect(mi.Ray3f(p + w * 2e-3, -w))
                ok = self.on_object(si) & (dr.norm(si.p - p) < 1e-3)
                surf = self.lens_face(si)
                okc += int(np.asarray(ok, bool).sum())
            else:
                surf = U(0); okc += j - i
            for m in ms:
                out[m][i:j] = np.asarray(self.slot(p, surf, w, 1, m), np.int64)
        return out, okc / max(n, 1)

    def light_along(self, xe, we, chunk=1 << 22):
        """Exact emitted radiance [n, 3] seen from the chain exits xe along we in this scene (the F1 estimand of WL119B per sample)."""
        n = len(xe); out = np.zeros((n, 3), np.float64)
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            p = mi.Point3f(*[F(np.ascontiguousarray(xe[i:j, k], np.float32)) for k in range(3)])
            w = mi.Vector3f(*[F(np.ascontiguousarray(we[i:j, k], np.float32)) for k in range(3)])
            ray = mi.Ray3f(p + w * 1e-4, w)
            si = self.scene.ray_intersect(ray)
            em = si.emitter(self.scene); hit = si.is_valid() & dr.neq(em, None)
            le = em.eval(si, hit)
            out[i:j] = np.stack([np.where(np.asarray(hit, bool), np.asarray(le[c], np.float64), 0.0) for c in range(3)], 1)
        return out

    # ------------------------------------------------------------------------------------------------ the Stage B walk
    def _redraw_entry(self, si, d, active, rs):
        """Table-probe re-draw of an object entry (si hit from outside along ray direction d): uniform point in its level-1 cell, direction
        uniform in the ECRO bin of the outgoing direction -d, WL119B validity rule, up to TRIES_SND draws. Returns (ray, ok)."""
        surf = self.lens_face(si) if self.obj_lens else U(0)
        got = B_(False); ps_s = mi.Point3f(0.0); wd_s = mi.Vector3f(0.0, 0.0, 1.0)
        for _ in range(TRIES_SND):
            uu = [rs.next_1d() for _ in range(4)]
            need = active & ~got
            ps, nn, wd = self._probe_start_obj(si.p, -d, surf, 1, 1, 'SA', uu)
            ok = need & (dr.dot(wd, nn) > 1e-3)
            sh = self.scene.ray_intersect(mi.Ray3f(ps + wd * 2e-3, -wd), ok)
            ok &= self.on_object(sh) & (dr.norm(sh.p - ps) < 1e-3)
            ps_s = dr.select(ok, ps, ps_s); wd_s = dr.select(ok, wd, wd_s); got |= ok
            rs.schedule_state(); dr.schedule(ps_s, wd_s, got); dr.eval()
            if not dr.any(active & ~got):          # every entry lane accepted: no further draws
                break
        return mi.Ray3f(ps_s + wd_s * 2e-3, -wd_s), got

    def _walk_sb(self, sampler, ray, thr, st, on_contrib, on_exit, G, out, rs, active=None, set_lobe=False, stats=None):
        """tracer123.Ctx._walk_in generalised: G None = the exact incident field (exits do not end the lane; NEE everywhere as the exact
        walk), else G = {'R', 'S' flat tables, 'lR', 'mR', 'lS', 'mS', and for out 'fit' 'T1'} with G_R and G_S read at their own
        encodings; out None / 'snd' / 'fit' acts at the first entry into the object from outside (class-1 probes)."""
        active = B_(True) if active is None else B_(active)
        scene = self.scene; ctx = mi.BSDFContext()
        prev_on = B_(False); entered = B_(False)
        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
            on_now = self.on_object(si)
            ent = active & on_now & ~prev_on & ~entered
            if out == 'snd' and dr.any(ent):
                ray2, ok2 = self._redraw_entry(si, ray.d, ent, rs)
                if stats is not None:
                    stats['entries'] += int(np.asarray(ent, bool).sum()); stats['exhausted'] += int(np.asarray(ent & ~ok2, bool).sum())
                active &= ~(ent & ~ok2)
                ray = mi.Ray3f(dr.select(ent, ray2.o, ray.o), dr.select(ent, ray2.d, ray.d))
                si = scene.ray_intersect(ray, active)
                on_now = self.on_object(si)
            elif out == 'fit':
                surf_e = self.lens_face(si) if self.obj_lens else U(0)
                slf = self.slot(si.p, surf_e, -ray.d, 1, 1)
                tv = mi.Color3f(*[dr.gather(F, G['T1'], slf * 3 + c, ent) for c in range(3)])
                on_exit(thr * tv, ent)
                if stats is not None:
                    stats['entries'] += int(np.asarray(ent, bool).sum())
                active &= ~ent
            entered |= ent
            if G is not None:
                ex = active & prev_on & ~on_now
                ps = st['prev_si']
                surf = self.lens_face(ps) if self.obj_lens else U(0)
                slR = self.slot(ps.p, surf, ray.d, G['lR'], G['mR']); slS = self.slot(ps.p, surf, ray.d, G['lS'], G['mS'])
                gR = mi.Color3f(*[dr.gather(F, G['R'], slR * 3 + c, ex) for c in range(3)])
                gS = mi.Color3f(*[dr.gather(F, G['S'], slS * 3 + c, ex) for c in range(3)])
                on_exit(thr * (gR + dr.select(st['ev1'] >= 2, gS, 0.0)), ex)
                active &= ~ex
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
            sup = on_now if G is not None else B_(False)           # binned input: NEE at object vertices suppressed (G_S carries it)
            act_nee = active & ~is_delta & ~sup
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
        """tracer123.Ctx.probe_reads_in (identical candidate / walk streams, rejection rule, outputs) with variants (name, level, m, mode,
        cls, inp, out): inp None (exact incident field) or a key of G; out None, 'snd' (class 1), 'fit' (class 1: T1 at the first entry;
        class 2: T2 at the SA-start slot, no walk). out None with inp None runs the WL119B exact walks (tracer_b), out None with a table
        the Stage A binned-input walk (tracer123), so these variants reproduce Stage A. Returns per variant img, blk, exhausted, n and,
        for 'snd' / 'fit', entry statistics."""
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        spp = reads.get('spp', 1)
        nl = int(reads['launch'].max()) + 1 if len(reads['pix']) else 1
        out_all = {}
        for (name, level, m, mode, cls, inp, outm) in variants:
            img = np.zeros((n_pix * 2, 3), np.float64); blk = np.zeros((nl * nblk * 2, 3), np.float64); exhausted = 0.0; nsel = 0
            stats = {'entries': 0, 'exhausted': 0}
            sel_all = np.nonzero(reads['cls'] == cls)[0]
            for c0 in range(0, len(sel_all), chunk_reads):
                ridx = sel_all[c0:c0 + chunk_reads]; n = len(ridx); nk = n * K
                g = lambda a: np.ascontiguousarray(np.repeat(reads[a][ridx], K, axis=0))
                P0 = mi.Point3f(*[F(g('p')[:, k]) for k in range(3)]); W0 = mi.Vector3f(*[F(g('w')[:, k]) for k in range(3)])
                S0 = U(g('surf').astype(np.uint32)); PID = I32(g('pid').astype(np.int32))
                chosen_p = np.zeros((nk, 3), np.float32); chosen_w = np.zeros((nk, 3), np.float32); okk = np.zeros(nk, bool)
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
                    else:
                        ps, nn = self._probe_start_rect(Pr, PIDr, level, mode, uu)
                        wd = nn
                        ok = B_(True) & (PIDr >= 0)
                    dr.eval(ok, ps, wd, nn); dr.sync_thread()
                    okh = np.asarray(ok, bool).reshape(len(todo), tries)
                    first = np.where(okh.any(1), okh.argmax(1), -1)
                    got = first >= 0
                    li = (np.nonzero(got)[0] * tries + first[got])
                    for arr, v in ((chosen_p, ps), (chosen_w, wd if cls == 2 else nn)):
                        arr[todo[got]] = np.stack([np.asarray(v.x)[li], np.asarray(v.y)[li], np.asarray(v.z)[li]], 1)
                    okk[todo[got]] = True
                    del rng, u, uu, Pr, Wr, Sr, PIDr, ps, nn, wd, ok
                exhausted += float((~okk).sum()); nsel += nk
                sampler = Rng(seed * 7919 + 50021 + (c0 // chunk_reads) * 131, nk)
                rs = Rng(seed * 7919 + 90011 + (c0 // chunk_reads) * 131, nk)       # entry re-draw stream ('snd' only)
                pp = mi.Point3f(*[F(chosen_p[:, k]) for k in range(3)]); ww = mi.Vector3f(*[F(chosen_w[:, k]) for k in range(3)])
                act = B_(okk)
                pixv = U(g('pix').astype(np.uint32)); lav = U(g('launch').astype(np.uint32))
                bidx = (pixv // res // bs_) * nb_side + (pixv % res) // bs_
                thr = mi.Color3f(*[F(g('thr')[:, k] / K) for k in range(3)])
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
                if cls == 2 and outm == 'fit':
                    # the fitted outgoing table of the object at the read's SA-start slot (lobe slot 0; the table has no lobe split)
                    sl2 = self.slot(pp, S0, ww, 1, 1)
                    tv = mi.Color3f(*[dr.gather(F, G[inp]['T2'], sl2 * 3 + c, act) for c in range(3)])
                    put(dr.select(act, tv, 0.0), act)
                elif cls == 2:
                    ray0 = mi.Ray3f(pp + ww * 2e-3, -ww); thr0 = mi.Spectrum(1.0)
                    if inp is None:
                        self._walk_probe(sampler, ray0, st, oc, active=act)
                    elif 'stageA' in G[inp]:
                        T1.Ctx._walk_in(self, sampler, ray0, thr0, st, oc, ox, G[inp]['stageA'], active=act, set_lobe=True)
                    else:
                        self._walk_sb(sampler, ray0, thr0, st, oc, ox, G[inp], None, rs, active=act, set_lobe=True)
                else:
                    fr = mi.Frame3f(ww)
                    wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                    si0 = dr.zeros(mi.SurfaceInteraction3f, nk); si0.p = pp; si0.n = ww
                    alb = self._albedo_of_patch(U(dr.maximum(I32(g('pid').astype(np.int32)), 0)))
                    st['prev_si'] = si0
                    ray0 = mi.Ray3f(pp + ww * 1e-4, fr.to_world(wl)); thr0 = mi.Spectrum(alb)
                    if outm is None and inp is None:
                        self._walk_from(sampler, ray0, thr0, st, oc, active=act)
                    elif outm is None and 'stageA' in G[inp]:
                        T1.Ctx._walk_in(self, sampler, ray0, thr0, st, oc, ox, G[inp]['stageA'], active=act)
                    else:
                        self._walk_sb(sampler, ray0, thr0, st, oc, ox, None if inp is None else G[inp], outm, rs, active=act, stats=stats)
                img += np.array(bufi, np.float64).reshape(-1, 3); blk += np.array(bufb, np.float64).reshape(-1, 3)
                del bufi, bufb, sampler, rs, st, pp, ww, act, thr, P0, W0, S0, PID
            out_all[name] = {'img': (img / spp).reshape(res, res, 2, 3), 'blk': (blk / spp).reshape(nl, nblk, 2, 3),
                             'exhausted': exhausted / max(nsel, 1), 'n': int(nsel), 'entries': stats['entries'],
                             'entry_exhausted': stats['exhausted']}
        return out_all


def g_to_dr(R, S, lR, mR, lS, mS, T1=None, T2=None):
    """One input variant in the flat Dr.Jit form of _walk_sb (+ the Stage A form 'stageA' when R and S share one encoding)."""
    f = lambda a: F(np.ascontiguousarray(a, np.float32).ravel())
    d = {'R': f(R), 'S': f(S), 'lR': int(lR), 'mR': int(mR), 'lS': int(lS), 'mS': int(mS)}
    if (lR, mR) == (lS, mS):
        d['stageA'] = {'R': d['R'], 'S': d['S'], 'level': int(lR), 'm': int(mR)}
    if T1 is not None:
        d['T1'] = f(T1); d['T2'] = f(T2)
    return d


def apply_op(op, G, nout):
    """EXC product: op = (o, i, v) aggregated entries (v = sum tau / valid count of output slot o); G [n_in, 3] -> [nout, 3]."""
    o, i, v = op
    return np.stack([np.bincount(o, weights=v * G[i, c], minlength=nout) for c in range(3)], 1)
