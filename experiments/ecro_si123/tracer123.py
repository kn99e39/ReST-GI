"""WL123 (ECRO source information preservation) Stage A tracer: binned-input controls of the dielectric (and opaque) object's incident
field. It imports the unchanged WL119B tracer (tracer_b: scene, layout, camera_b with recorded event-2 reads, the Stage D probe start
rules) and the WL119A tracer (tracer_d01: walk structure, Rng, scatter_add) and adds:

  * incident_tables(): the object's COMPLETE incident field binned at several input encodings (level, m) at once:
      G_R[slot] = cos-weighted mean, over the cell (uniform area) x the (sub-)bin of the cell's patch-centre frame (clamped below its
                  horizon into ring 0: the _lookup binning), of the non-emitted incident radiance L_R(p, w) arriving at the object point p
                  from the outward direction w (everything after the first vertex y hit from p along w: y's NEE, y's BSDF continuation, the
                  whole remaining path; y's own emission excluded);
      G_S[slot] = the same mean of the direct emission L_e seen from p along w (next-event estimation at p, binned by the light direction);
    one sample set (uniform points in the cells of the finest level, directions uniform in the hemisphere of the TRUE normal) is binned
    under every encoding (the cells of coarser levels are unions of equal-area finer cells; each encoding bins in its own cell frames), the
    cos-weighted slot measure W[slot] = int int max(w . n_true, 0) dw dA / A is estimated from `den_mult` times more untraced directions;
  * the binned-input walk (_walk_in): the exact R1 walk until the path first LEAVES the object (previous vertex on the object, current hit
    not on it; exit point = the previous vertex, exit direction = the ray direction); there it scores thr * (G_R + [ev1 >= 2] G_S) at the
    exit's slot of the encoding and ends. The incident field of the object is thereby replaced by its binned (cell x bin, cos-weighted)
    average while the object's own transport (smooth-dielectric excursion; opaque: the Lambert bounce) stays exact; NEE at object vertices
    is suppressed (G_S carries the direct light; smooth dielectrics have no NEE anyway). Before the first object visit the walk is the
    exact walk with the same random-number consumption (common random numbers with the exact probe);
  * probe_reads_in(): tracer_b.Ctx.probe_reads with an input variant per probe: (name, level, m, mode, cls, inp) with inp None (exact
    incident field, the WL119B probe) or the key of an incident-table encoding. Output modes and probe start rules are those of WL119B
    (cls 2: pt / S / A / SA; cls 1: pt1 / S1).
Nothing of WL119A / WL119B is modified."""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_d01b')); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402
import tracer_b as TB  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
Rng, scatter_add = TB.Rng, TB.scatter_add
MAXD = TB.MAXD
TWO_PI = 2 * math.pi
ENC = {'c1': (1, 1), 's1': (4, 1), 'c16': (1, 16), 's16': (4, 16)}      # input encodings (object grid level, angular sub-bins per bin)
FINE = 4                                                                 # sampling level of the incident tables (finest encoding level)


class Ctx(TB.Ctx):

    # ------------------------------------------------------------------------------------------------ geometry helpers
    def on_object(self, si):
        return si.is_valid() & dr.eq(si.shape, self.obj) & self.has_obj

    def n_cells(self, level):
        return C.SPH_NPHI * C.SPH_NZ * level * level if self.obj_sphere else LB.n_patches(level)

    def _surf_of_cell(self, cell, level):
        if not self.obj_lens:
            return U(0)
        nr, ns, nrim, nb = LB.grid(level); ncap = nr * ns
        return dr.select(cell >= 2 * ncap, U(2), cell // ncap)

    def slot(self, p, surf, w, level, m):
        """Slot index (cell * 64 m + bin * m + sub-bin) of the object point p (lens face surf) and the outward direction w at the encoding
        (level, m): the object branch of tracer_b.Ctx._lookup (cell of the grid at `level`, that cell's patch-centre frame, ring clamped
        to [0, NZ k - 1], k = sqrt m)."""
        k = int(round(math.sqrt(m)))
        cell = self.sphere_cell(p, level)[0] if self.obj_sphere else self.lens_cell(p, surf, level)[0]
        t, bv, n = self._cell_frame(cell, level)
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
        zb = U(dr.clamp(dr.floor(z * C.NZ * k), 0, C.NZ * k - 1))
        pb = U(dr.clamp(dr.floor((dr.atan2(y, x) + math.pi) * (C.NPHI * k / TWO_PI)), 0, C.NPHI * k - 1))
        bn = (zb // k) * C.NPHI + (pb // k); sb = (zb % k) * k + (pb % k)
        return cell * (C.NB * m) + bn * m + sb

    # ------------------------------------------------------------------------------------------------ incident tables
    def incident_tables(self, n_dir, seed, encs=ENC, den_mult=4, chunk_lanes=1 << 22):
        """Binned complete incident field of the object at every encoding of encs (see the module docstring). n_dir directions (and one
        NEE light sample) per cell of level FINE. Returns {name: {'R': G_R [ncell, 64 m, 3], 'S': G_S, 'W': W [ncell, 64 m], 'n': traced
        samples per slot [ncell, 64 m], 'level', 'm'}} (float32; slots with W = 0 hold 0)."""
        assert self.obj_sphere or self.obj_lens
        nf = self.n_cells(FINE)
        acc = {e: {'R': np.zeros((self.n_cells(l) * C.NB * m, 3)), 'S': np.zeros((self.n_cells(l) * C.NB * m, 3)),
                   'W': np.zeros(self.n_cells(l) * C.NB * m), 'n': np.zeros(self.n_cells(l) * C.NB * m)} for e, (l, m) in encs.items()}
        tot = nf * n_dir; nch = max(1, -(-tot // chunk_lanes)); per = -(-n_dir // nch)
        for kk in range(nch):
            n = nf * per
            sampler = Rng(seed * 7919 + 300 + kk, n)
            lane = dr.arange(U, n); cell = lane // per
            u2 = sampler.next_2d()
            p, nn, _ = self._cell_point(cell, FINE, u2.x, u2.y)
            surf = self._surf_of_cell(cell, FINE)
            fr = mi.Frame3f(nn)
            u3 = sampler.next_2d()
            wl = mi.warp.square_to_uniform_hemisphere(u3)
            w = fr.to_world(wl); cs = wl.z
            # direct emission seen from p: one NEE sample of the light (visibility tested), binned by the light direction
            si0 = dr.zeros(mi.SurfaceInteraction3f, n); si0.p = p; si0.n = nn; si0.sh_frame = mi.Frame3f(nn); si0.wi = mi.Vector3f(0, 0, 1)
            dsn, emw = self.scene.sample_emitter_direction(si0, sampler.next_2d(), True, B_(True))
            cl = dr.dot(dsn.d, nn); okl = (cl > 1e-6) & (dsn.pdf > 0)
            e_s = dr.select(okl, emw * cl, 0.0)
            # complete non-emitted incident radiance along w (the R1 walk from p: the hit y is probe event 2, its emission excluded)
            buf = dr.zeros(F, n * 3); dr.eval(buf)
            st = self.init_state(n, ev_start=1, first=False, prev_delta=True); st['prev_si'] = si0

            def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                mm = mask & (st_['ev1'] >= 2)
                v = dr.select(mm, val, 0.0)
                scatter_add(buf, [(v[c], lane * 3 + c, mm) for c in range(3)])
            self._walk_from(sampler, mi.Ray3f(p + nn * 1e-4, w), mi.Spectrum(1.0), st, oc)
            lr = mi.Color3f(*[dr.gather(F, buf, lane * 3 + c) for c in range(3)])
            for e, (l, m) in encs.items():
                ns_ = self.n_cells(l) * C.NB * m
                bR = dr.zeros(F, ns_ * 3); bS = dr.zeros(F, ns_ * 3); bn_ = dr.zeros(F, ns_); dr.eval(bR, bS, bn_)
                sl = self.slot(p, surf, w, l, m); slS = self.slot(p, surf, dsn.d, l, m)
                scatter_add(bR, [(lr[c] * cs, sl * 3 + c, B_(True)) for c in range(3)])
                scatter_add(bS, [(e_s[c], slS * 3 + c, okl) for c in range(3)])
                scatter_add(bn_, [(F(1.0), sl, B_(True))])
                acc[e]['R'] += np.array(bR, np.float64).reshape(-1, 3); acc[e]['S'] += np.array(bS, np.float64).reshape(-1, 3)
                acc[e]['n'] += np.array(bn_, np.float64)
                del bR, bS, bn_
            # untraced directions for the slot measure (den_mult per traced lane)
            for j in range(den_mult):
                ud = sampler.next_2d(); upt = sampler.next_2d()
                pd, nd, _ = self._cell_point(cell, FINE, upt.x, upt.y)
                wd = mi.warp.square_to_uniform_hemisphere(ud)
                wdw = mi.Frame3f(nd).to_world(wd)
                for e, (l, m) in encs.items():
                    ns_ = self.n_cells(l) * C.NB * m
                    bW = dr.zeros(F, ns_); dr.eval(bW)
                    scatter_add(bW, [(wd.z, self.slot(pd, surf, wdw, l, m), B_(True))])
                    acc[e]['W'] += np.array(bW, np.float64)
                    del bW
            del buf, sampler, st
        out = {}
        for e, (l, m) in encs.items():
            nc = (nf // self.n_cells(l)) * per * nch          # traced lanes per cell of this encoding
            W = TWO_PI * acc[e]['W'] / (nc * den_mult)          # cos-weighted slot measure (sr), cell-averaged
            num_R = TWO_PI * acc[e]['R'] / nc                    # int L_R cos dw, cell-averaged
            num_S = acc[e]['S'] / nc                             # int L_e cos dw (NEE), cell-averaged
            ok = W > 0
            GR = np.where(ok[:, None], num_R / np.where(ok, W, 1)[:, None], 0.0)
            GS = np.where(ok[:, None], num_S / np.where(ok, W, 1)[:, None], 0.0)
            sh = (self.n_cells(l), C.NB * m)
            out[e] = {'R': GR.reshape(*sh, 3).astype(np.float32), 'S': GS.reshape(*sh, 3).astype(np.float32),
                      'W': W.reshape(sh).astype(np.float32), 'n': acc[e]['n'].reshape(sh).astype(np.float32), 'level': l, 'm': m}
        return out

    # ------------------------------------------------------------------------------------------------ binned-input walk
    def _walk_in(self, sampler, ray, thr, st, on_contrib, on_exit, G, active=None, set_lobe=False):
        """The R1 walk (tracer_d01.Ctx._walk_from / tracer_b.Ctx._walk_probe with the first-interaction lobe) with the object's incident
        field replaced by the encoding G = {'R': Float, 'S': Float (flat slot tables), 'level', 'm'} at the first exit from the object
        (on_exit(value, mask) receives thr * (G_R + [ev1 >= 2] G_S); the lane ends there). Random numbers consumed as the exact walk up
        to the exit. set_lobe: record the first interaction's lobe in st['lobe'] (class-2 probes, as tracer_b.Ctx._walk_probe)."""
        active = B_(True) if active is None else B_(active)
        scene = self.scene; ctx = mi.BSDFContext()
        prev_on = B_(False)
        lv, m = G['level'], G['m']
        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
            on_now = self.on_object(si)
            ex = active & prev_on & ~on_now
            ps = st['prev_si']
            surf = self.lens_face(ps) if self.obj_lens else U(0)
            sl = self.slot(ps.p, surf, ray.d, lv, m)
            gR = mi.Color3f(*[dr.gather(F, G['R'], sl * 3 + c, ex) for c in range(3)])
            gS = mi.Color3f(*[dr.gather(F, G['S'], sl * 3 + c, ex) for c in range(3)])
            val = thr * (gR + dr.select(st['ev1'] >= 2, gS, 0.0))
            on_exit(val, ex)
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
            act_nee = active & ~is_delta & ~on_now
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
            dr.schedule(ray, thr, active, prev_on, st['ev1'], st['dmed'], st['prev_si'], st['prev_pdf'], st['prev_delta'], st['first'],
                        st['prev_obj_delta'], *([st['lobe']] if 'lobe' in st else []))
            dr.eval()
            if not dr.any(active):
                break

    # ------------------------------------------------------------------------------------------------ probes with input variants
    def probe_reads_in(self, reads, variants, seed, G, K=1, rounds=8, tries=8, chunk_reads=1 << 17):
        """tracer_b.Ctx.probe_reads (identical candidate / walk streams, rejection rule, outputs) with variants (name, level, m, mode, cls,
        inp): inp None = the exact incident field (the WL119B probe), else a key of G ({key: {'R', 'S' flat Dr.Jit tables, 'level', 'm'}})
        = the binned-input walk (_walk_in). Returns per variant img [res, res, 2, 3], blk [n_launch, n_blocks, 2, 3], exhausted, n."""
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        spp = reads.get('spp', 1)
        nl = int(reads['launch'].max()) + 1 if len(reads['pix']) else 1
        out = {}
        for (name, level, m, mode, cls, inp) in variants:
            img = np.zeros((n_pix * 2, 3), np.float64); blk = np.zeros((nl * nblk * 2, 3), np.float64); exhausted = 0.0; nsel = 0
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
                if cls == 2:
                    ray0 = mi.Ray3f(pp + ww * 2e-3, -ww); thr0 = mi.Spectrum(1.0)
                else:
                    fr = mi.Frame3f(ww)
                    wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                    si0 = dr.zeros(mi.SurfaceInteraction3f, nk); si0.p = pp; si0.n = ww
                    alb = self._albedo_of_patch(U(dr.maximum(I32(g('pid').astype(np.int32)), 0)))
                    st['prev_si'] = si0
                    ray0 = mi.Ray3f(pp + ww * 1e-4, fr.to_world(wl)); thr0 = mi.Spectrum(alb)
                if inp is None:
                    if cls == 2:
                        self._walk_probe(sampler, ray0, st, oc, active=act)
                    else:
                        self._walk_from(sampler, ray0, thr0, st, oc, active=act)
                else:
                    self._walk_in(sampler, ray0, thr0, st, oc, ox, G[inp], active=act, set_lobe=(cls == 2))
                img += np.array(bufi, np.float64).reshape(-1, 3); blk += np.array(bufb, np.float64).reshape(-1, 3)
                del bufi, bufb, sampler, st, pp, ww, act, thr, P0, W0, S0, PID
            out[name] = {'img': (img / spp).reshape(res, res, 2, 3), 'blk': (blk / spp).reshape(nl, nblk, 2, 3),
                         'exhausted': exhausted / max(nsel, 1), 'n': int(nsel)}
        return out


def gtab_to_dr(G):
    """{key: incident tables of one encoding (numpy)} -> the flat Dr.Jit form probe_reads_in reads."""
    return {k: {'R': F(np.ascontiguousarray(v['R'], np.float32).ravel()), 'S': F(np.ascontiguousarray(v['S'], np.float32).ravel()),
                'level': int(v['level']), 'm': int(v['m'])} for k, v in G.items()}
