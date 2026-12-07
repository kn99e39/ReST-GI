"""WL120 (OCQ v1) tracer: tracer_b.Ctx (unchanged WL119B camera estimator Q, tags, reads, probes) plus
  * a scene builder with rigid rotation of the object (lens) about its centre (LZ_rot), and
  * the OCQ probe engine on recorded R1 event-2 reads (tracer_b.Ctx.camera_b(record='c2' / 'c12')).

Class-2 reads (x2 on the dielectric outer surface; the read value is the radiance leaving x2 towards x1 carried by camera events >= 3):
  pt120     exact point, exact direction, the WL119B 'pt' semantics (an observer ray hits x2 from outside, the native dielectric BSDF is
            sampled, probe events >= 2 count) on this engine's random streams;
  OCQ       per probe sample one optical branch is chosen with probability tau_b / sum tau (exact traversal: corr120.enumerate_branches;
            or a compressed map: corr120.CorrMap.query, the external reflection always exact), its pre-image external ray is cast and
            the first external hit r is evaluated: 0 if r is the emitter (that path is camera event 2 = LOW) or nothing, otherwise r's
            total outgoing radiance towards the object.  The read value is sum tau times that radiance (times the read throughput).
  External field at r (Lambert surfaces): direct (NEE at the point, visibility-tested: the dielectric occludes, as ECRO's source term)
  + a cosine gather from the point under R1 counting (the point is event 1; contributions at events >= 2), split into the dielectric-
  direct tag dd (event 2 is a dielectric excursion followed directly by the emitter) and the rest.  Points: the exact hit ('x') or a
  uniform point in r's room cell at level l (l x l sub-cells of the 25 cm patch; 'S<l>': the value an oracle room table at that layout
  returns).  Variants assembled from the same lanes (common random numbers):
     ocq_x = dir_x + dd_x + rest_x;   ocq_S<l> = dir_l + dd_l + rest_l;   ocq_Sd<l> = dir_x + dd_l + rest_l (diagnostic);
     ocq_Sdd<l> = dir_x + dd_x + rest_l (diagnostic);   <map> = exact-point value at the map's pre-image;  <map>_S<l>.
  Random numbers: the OCQ variants of one read share their lanes (branch choice, cell points, NEE and gather streams: common random
  numbers among the OCQ arms); pt120 walks on its own stream (independent of the OCQ arms: no common random numbers between pt120 and
  any OCQ arm).  The WL119B probes (pt, SA_*) keep their own WL119B common random numbers.
  Auxiliary per-pixel images (not arms; read throughput applied): 'ocq_x_tir' (the part of ocq_x carried by a sampled branch with a TIR),
  'drop' (read throughput x (residual inside after KMAX internal reflections + lost), i.e. the unrouted throughput) and 'thr' (read
  throughput of the valid class-2 reads), so drop / thr is the unrouted share per pixel.
Class-1 reads (x2 on a room rectangle; diagnostic D-dd): gather at the exact point / a cell point (no NEE: direct at x2 is LOW):
     c1_pt1 = dd_x + rest_x;   c1_S<l> = dd_l + rest_l;   c1_Ddd<l> = dd_x + rest_l (dielectric-direct at the exact point).
Every variant returns an image [res, res, 2, 3] (slot 0 external reflection / room read, slot 1 transmission) and per-launch 8 x 8
block sums [n_launch, n_blocks, 2, 3], as tracer_b.Ctx.probe_reads (the WL119B Stage D metric applies unchanged).
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import corr120 as CR  # noqa: E402
import tracer_b as TB  # noqa: E402
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
Rng, scatter_add = TB.Rng, TB.scatter_add
INV_PI = 1.0 / math.pi


def rot_transform(c, axis, deg):
    T = mi.ScalarTransform4f
    return T.translate([float(v) for v in c]) @ T.rotate([float(v) for v in axis], float(deg)) @ T.translate([-float(v) for v in c])


def scene_dict120(cfg, cam='V0', res=256, spp=64, seed=0, integrator='path', root=None):
    """tracer_b.scene_dict; an object with cfg['object']['rot'] = {'axis': [..], 'deg': d} is rotated about its centre (lens PLY and
    plate by a to_world transform; the canonical-pose PLY is reused)."""
    o = cfg['object']
    rot = o.get('rot')
    base = dict(cfg); base['object'] = {k: v for k, v in o.items() if k != 'rot'}
    d = TB.scene_dict(base, cam, res, spp, seed, integrator, root=root)
    if rot:
        assert o['shape'] == 'lens', 'rotation is implemented for the lens only'
        tw = rot_transform(o['c'], rot['axis'], rot['deg'])
        for key in ('object', 'plate'):
            if key in d:
                d[key]['to_world'] = tw
    return d


class Ctx120(TB.Ctx):
    """tracer_b.Ctx with scene_dict120 (rotation) and the OCQ probe engine.  The initialisation equals tracer_b.Ctx.__init__ except for
    the scene builder.  For a rotated lens the WL119B lens patch layout (axis +y) does not describe the rotated object: its object-cell
    lookups (G probes, tables) are not used on rotated configurations."""

    def __init__(self, cfg, cam='V0', res=256, root=None):
        self.cfg = cfg; self.cam = cam; self.res = res; self.root = root
        self.scene = mi.load_dict(scene_dict120(cfg, cam, res, 1, 0, None, root=root))
        cfg_l = dict(cfg); cfg_l['object'] = {k: v for k, v in cfg['object'].items() if k != 'rot'}
        self.L = CB.Layout(cfg_l)
        ptr = {s.id(): s for s in self.scene.shapes()}
        self.rect_ptrs = [mi.ShapePtr(ptr[r[0]]) for r in C.rects()]
        self.has_obj = 'object' in ptr
        self.obj = mi.ShapePtr(ptr['object'] if self.has_obj else ptr['floor'])
        kind = cfg['object']['kind']
        self.obj_diel = self.has_obj and kind in CB.DIEL_KINDS
        self.obj_null = self.has_obj and kind in CB.NULL_KINDS
        self.obj_rough = self.has_obj and kind in CB.ROUGH_DIEL
        self._not_rough = not self.obj_rough
        self.obj_sphere = cfg['object']['shape'] == 'sphere'
        self.obj_lens = cfg['object']['shape'] == 'lens'
        self.PTB = F(self.L.ptb().ravel())
        self.RT = F(self.L.rect_table().ravel())
        self.CB = U(self.L.CBASE.astype(np.uint32)); self.CL = U(self.L.CLEV.astype(np.uint32))
        self.ALB = F(np.array([C.ALBEDO.get(m, (0, 0, 0)) for m in range(CB.NMAT)], np.float32).ravel())
        self.SC = mi.Point3f(*[float(v) for v in self.L.SC])
        lc = self.L.LC if self.obj_lens else np.zeros(3)
        self.LCv = mi.Point3f(*[float(v) for v in lc])
        ct, cb = LB.cap_centres(lc)
        self.CTOP = mi.Point3f(*[float(v) for v in ct]); self.CBOT = mi.Point3f(*[float(v) for v in cb])
        fr = LB.face_ranges(); self.FR_TOP, self.FR_BOT = fr['top'][1], fr['bottom'][1]
        self.sensor = self.scene.sensors()[0] if self.scene.sensors() else None
        self.ior = CR.ior_of(kind) if (self.has_obj and kind in CB.SMOOTH_DIEL) else None

    # ------------------------------------------------------------------------------------------------ external field at a point
    def _point_eval(self, p, n, alb, wseed, nk, u_nee, active, want_dir=True):
        """Lambert point estimator at points p (normal n facing the incoming side, albedo alb): direct (NEE, visibility-tested) and the
        R1 gather (point = event 1, contributions at events >= 2) split into dd (event 2 = dielectric excursion, emitter next) and rest.
        Returns (direct Color3f, dd Color3f, rest Color3f) per lane.  The gather uses the lane stream seeded by wseed (identical for
        every point evaluated with the same wseed: common random numbers)."""
        act = B_(active)
        si0 = dr.zeros(mi.SurfaceInteraction3f, nk); si0.p = p; si0.n = n; si0.sh_frame = mi.Frame3f(n); si0.wi = mi.Vector3f(0, 0, 1)
        if want_dir:
            ds, emw = self.scene.sample_emitter_direction(si0, u_nee, True, act)
            cs = dr.maximum(dr.dot(ds.d, n), 0.0)
            direct = dr.select(act & (ds.pdf > 0), alb * (INV_PI * cs) * emw, mi.Color3f(0.0))
        else:
            direct = mi.Color3f(0.0)
        lane = dr.arange(U, nk)
        bdd = dr.zeros(F, nk * 3); bre = dr.zeros(F, nk * 3); dr.eval(bdd, bre)
        sampler = Rng(wseed, nk)
        fr = mi.Frame3f(n)
        wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
        st = self.init_state(nk, ev_start=1, first=False, prev_delta=True); st['prev_si'] = si0

        def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
            m = mask & (st_['ev1'] >= 2)
            dd = m & dr.eq(st_['ev1'], 2) & B_(fam_un) & B_(emitter_hit)
            re = m & ~dd
            v = dr.select(m, val, 0.0)
            scatter_add(bdd, [(v[c], lane * 3 + c, dd) for c in range(3)])
            scatter_add(bre, [(v[c], lane * 3 + c, re) for c in range(3)])
        self._walk_from(sampler, mi.Ray3f(p + n * 1e-4, fr.to_world(wl)), mi.Spectrum(alb), st, oc, active=act)
        g = lambda b: mi.Color3f(dr.gather(F, b, lane * 3), dr.gather(F, b, lane * 3 + 1), dr.gather(F, b, lane * 3 + 2))
        out = (direct, g(bdd), g(bre))
        dr.eval(*out)
        del bdd, bre, sampler, st
        return out

    def _ext_hits(self, o, d, active):
        """First external hit of pre-image rays (o, d): returns (si, kind) with kind 0 nothing / invalid, 1 emitter, 2 room rectangle,
        3 other surface (e.g. the black plate).  A ray whose origin fell inside the object (map extrapolation) and hits the object from
        inside is continued once from that hit."""
        act = B_(active)
        si = self.scene.ray_intersect(mi.Ray3f(o, d), act)
        inside = act & si.is_valid() & dr.eq(si.shape, self.obj)
        if dr.any(inside):
            si2 = self.scene.ray_intersect(si.spawn_ray(d), inside)
            si = dr.select(inside, si2, si)
        valid = act & si.is_valid()
        em = valid & dr.neq(si.emitter(self.scene, valid), None)
        ri = self.rect_index(si)
        rect = valid & ~em & (ri >= 0)
        other = valid & ~em & ~rect & dr.neq(si.shape, self.obj)
        kind = dr.select(em, U(1), dr.select(rect, U(2), dr.select(other, U(3), U(0))))
        return si, kind

    def _ext_points(self, si, kind, d, levels, u_ab):
        """Evaluation points of the external hit: 'x' (exact) and per level l a uniform point (u_ab) in the hit's l x l room sub-cell
        (rectangles; other surfaces keep the exact point).  Returns {key: (point, normal facing -d)} and the albedo."""
        n = si.n
        n = dr.select(dr.dot(n, -d) < 0, -n, n)
        alb = si.bsdf().eval_diffuse_reflectance(si, kind >= 2)
        alb = dr.select(kind >= 2, alb, mi.Color3f(0.0))
        pts = {'x': (si.p, n)}
        pid, _, _ = self.locate(si, -d, 1)
        for l in levels:
            q, nq = self._probe_start_rect(si.p, pid, l, 'S1', u_ab)
            nq = dr.select(dr.dot(nq, -d) < 0, -nq, nq)
            isr = dr.eq(kind, 2) & (pid >= 0)
            pts[l] = (dr.select(isr, q, si.p), dr.select(isr, nq, n))
        return pts, alb

    # ------------------------------------------------------------------------------------------------ class-2 OCQ reads
    def ocq_reads(self, reads, seed, K=4, levels=(1, 2, 4), maps=(), pt=True, exact=True, chunk_reads=1 << 16):
        """OCQ probe images on recorded class-2 reads.  maps: list of (name, CorrMap, to_obj, from_obj, map_levels).  Returns
        {variant: {'img', 'blk', 'n'}}, a diagnostics dict and the auxiliary images {'ocq_x_tir', 'drop', 'thr'} ([res, res, 3];
        the first only when exact is True)."""
        assert self.ior is not None, 'OCQ needs a smooth dielectric object'
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        spp = reads.get('spp', 1); nl = int(reads['launch'].max()) + 1 if len(reads['pix']) else 1
        names = []
        if pt:
            names.append('pt120')
        if exact:
            names += ['ocq_x'] + [f'ocq_{t}{l}' for l in levels for t in ('S', 'Sd', 'Sdd')]
        for (mn, _, _, _, ml) in maps:
            names += [mn] + [f'{mn}_S{l}' for l in ml]
        acc = {k: (dr.zeros(F, n_pix * 2 * 3), dr.zeros(F, nl * nblk * 2 * 3)) for k in names}
        auxn = (['ocq_x_tir'] if exact else []) + ['drop', 'thr']
        aux = {k: dr.zeros(F, n_pix * 3) for k in auxn}
        dr.eval(*[x for v in acc.values() for x in v], *aux.values())
        diag = {k: 0.0 for k in ('lanes', 'valid', 'w_emitter', 'w_nothing', 'w_rect', 'w_other', 'w_R', 'w_T', 'w_tir', 'resid', 'lost',
                                 'tau_sum')}
        sel_all = np.nonzero(reads['cls'] == 2)[0]
        for c0 in range(0, len(sel_all), chunk_reads):
            ridx = sel_all[c0:c0 + chunk_reads]; n = len(ridx); nk = n * K; ci = c0 // chunk_reads
            g = lambda a: np.ascontiguousarray(np.repeat(reads[a][ridx], K, axis=0))
            P = mi.Point3f(*[F(g('p')[:, k]) for k in range(3)]); W = mi.Vector3f(*[F(g('w')[:, k]) for k in range(3)])
            surf = U(g('surf').astype(np.uint32))
            thr = mi.Color3f(*[F(g('thr')[:, k] / K) for k in range(3)])
            pixv = U(g('pix').astype(np.uint32)); lav = U(g('launch').astype(np.uint32))
            bidx = (pixv // res // bs_) * nb_side + (pixv % res) // bs_
            us = Rng(seed * 7919 + ci * 131 + 1, nk)
            u_br = us.next_1d(); u_ab = [us.next_1d(), us.next_1d()]; u_nee = us.next_2d()
            wseed = seed * 7919 + ci * 131 + 50021

            def put(name, val, lobe, mask):
                bi, bb = acc[name]
                s1 = pixv * 2 + lobe; s2 = (lav * nblk + bidx) * 2 + lobe
                v = dr.select(mask, val, mi.Color3f(0.0))
                scatter_add(bi, [(thr[c] * v[c], s1 * 3 + c, mask) for c in range(3)])
                scatter_add(bb, [(thr[c] * v[c], s2 * 3 + c, mask) for c in range(3)])

            def put_aux(name, val, mask):
                v = dr.select(mask, val, mi.Color3f(0.0))
                scatter_add(aux[name], [(thr[c] * v[c], pixv * 3 + c, mask) for c in range(3)])

            if pt:
                sampler = Rng(wseed + 7, nk)
                st = self.init_state(nk); st['lobe'] = U(0)
                bi, bb = acc['pt120']

                def ocp(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                    mm = mask & (st_['ev1'] >= 2)
                    v = dr.select(mm, val, 0.0)
                    s1 = pixv * 2 + st_['lobe']; s2 = (lav * nblk + bidx) * 2 + st_['lobe']
                    scatter_add(bi, [(thr[c] * v[c], s1 * 3 + c, mm) for c in range(3)])
                    scatter_add(bb, [(thr[c] * v[c], s2 * 3 + c, mm) for c in range(3)])
                _, okp = CR.surface_hit(self.scene, self.obj, P, W)
                self._walk_probe(sampler, mi.Ray3f(P + W * 2e-3, -W), st, ocp, active=okp)
                del sampler, st
            br = CR.enumerate_branches(self.scene, self.obj, self.ior, P, W)
            ok = br['ok']
            dr.eval(ok); dr.sync_thread()
            diag['lanes'] += nk; diag['valid'] += float(np.asarray(ok, bool).sum())
            put_aux('thr', mi.Color3f(1.0), ok)
            put_aux('drop', mi.Color3f(br['resid'] + br['lost']), ok)
            idx, tot = CR.choose_branch(br['tau'], u_br)
            if exact:
                o = CR.select_by_index(br['org'], idx, mi.Point3f); d = CR.select_by_index(br['dir'], idx, mi.Vector3f)
                tir = CR.select_by_index(br['tir'], idx, mi.Bool)
                si, kind = self._ext_hits(o, d, ok & (tot > 0))
                pts, alb = self._ext_points(si, kind, d, levels, u_ab)
                ev = {}
                live = ok & (tot > 0) & (kind >= 2)
                for key, (pp, nn) in pts.items():
                    ev[key] = self._point_eval(pp, nn, alb, wseed, nk, u_nee, live)
                lobe = dr.select(dr.eq(idx, 0), U(0), U(1))
                wt = mi.Color3f(tot)
                dx, ddx, rex = ev['x']
                put('ocq_x', wt * (dx + ddx + rex), lobe, live)
                put_aux('ocq_x_tir', wt * (dx + ddx + rex), live & tir)
                for l in levels:
                    dl, ddl, rel = ev[l]
                    put(f'ocq_S{l}', wt * (dl + ddl + rel), lobe, live)
                    put(f'ocq_Sd{l}', wt * (dx + ddl + rel), lobe, live)
                    put(f'ocq_Sdd{l}', wt * (dx + ddx + rel), lobe, live)
                # diagnostics (throughput-weighted lane shares; the read throughput is not applied)
                tw = dr.select(ok, tot, 0.0)
                for key, m in (('w_emitter', dr.eq(kind, 1)), ('w_nothing', dr.eq(kind, 0)), ('w_rect', dr.eq(kind, 2)),
                               ('w_other', dr.eq(kind, 3)), ('w_R', dr.eq(idx, 0)), ('w_T', idx > 0), ('w_tir', tir)):
                    diag[key] += float(dr.sum(dr.select(ok & m, tw, 0.0))[0])
                diag['tau_sum'] += float(dr.sum(tw)[0])
                diag['resid'] += float(dr.sum(br['resid'])[0]); diag['lost'] += float(dr.sum(br['lost'])[0])
                del si, pts, ev
            for (mn, cmap, to_obj, from_obj, ml) in maps:
                orgs, dirs, taus = cmap.query(P, W, surf, to_obj, from_obj)
                taus_all = [br['tau'][0]] + [dr.select(ok, t, 0.0) for t in taus]
                orgs_all = [br['org'][0]] + orgs; dirs_all = [br['dir'][0]] + dirs
                idm, totm = CR.choose_branch(taus_all, u_br)
                o = CR.select_by_index(orgs_all, idm, mi.Point3f); d = dr.normalize(CR.select_by_index(dirs_all, idm, mi.Vector3f))
                si, kind = self._ext_hits(o, d, ok & (totm > 0))
                pts, alb = self._ext_points(si, kind, d, ml, u_ab)
                live = ok & (totm > 0) & (kind >= 2)
                lobe = dr.select(dr.eq(idm, 0), U(0), U(1))
                wt = mi.Color3f(totm)
                dx, ddx, rex = self._point_eval(pts['x'][0], pts['x'][1], alb, wseed, nk, u_nee, live)
                put(mn, wt * (dx + ddx + rex), lobe, live)
                for l in ml:
                    dl, ddl, rel = self._point_eval(pts[l][0], pts[l][1], alb, wseed, nk, u_nee, live)
                    put(f'{mn}_S{l}', wt * (dl + ddl + rel), lobe, live)
                del si, pts
            del br, P, W, thr, us
        out = {}
        for k, (bi, bb) in acc.items():
            out[k] = {'img': (np.array(bi, np.float64) / spp).reshape(res, res, 2, 3),
                      'blk': (np.array(bb, np.float64) / spp).reshape(nl, nblk, 2, 3), 'n': int(len(sel_all) * K)}
        auxo = {k: (np.array(v, np.float64) / spp).reshape(res, res, 3) for k, v in aux.items()}
        return out, diag, auxo

    # ------------------------------------------------------------------------------------------------ class-1 D-dd diagnostic
    def c1_reads(self, reads, seed, K=4, levels=(1, 4), chunk_reads=1 << 16):
        """Class-1 reads (x2 on a room rectangle): exact-point and cell-point gathers with the dielectric-direct tag (D-dd diagnostic)."""
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        spp = reads.get('spp', 1); nl = int(reads['launch'].max()) + 1 if len(reads['pix']) else 1
        names = ['c1_pt1'] + [f'c1_{t}{l}' for l in levels for t in ('S', 'Ddd')]
        acc = {k: (dr.zeros(F, n_pix * 2 * 3), dr.zeros(F, nl * nblk * 2 * 3)) for k in names}
        dr.eval(*[x for v in acc.values() for x in v])
        sel_all = np.nonzero(reads['cls'] == 1)[0]
        for c0 in range(0, len(sel_all), chunk_reads):
            ridx = sel_all[c0:c0 + chunk_reads]; n = len(ridx); nk = n * K; ci = c0 // chunk_reads
            g = lambda a: np.ascontiguousarray(np.repeat(reads[a][ridx], K, axis=0))
            P = mi.Point3f(*[F(g('p')[:, k]) for k in range(3)])
            PID = I32(g('pid').astype(np.int32))
            thr = mi.Color3f(*[F(g('thr')[:, k] / K) for k in range(3)])
            pixv = U(g('pix').astype(np.uint32)); lav = U(g('launch').astype(np.uint32))
            bidx = (pixv // res // bs_) * nb_side + (pixv % res) // bs_
            us = Rng(seed * 7919 + ci * 131 + 3, nk)
            u_ab = [us.next_1d(), us.next_1d()]; u_nee = us.next_2d()
            wseed = seed * 7919 + ci * 131 + 70001
            ok = PID >= 0
            alb = self._albedo_of_patch(U(dr.maximum(PID, 0)))
            px, nx = self._probe_start_rect(P, PID, 1, 'pt1', u_ab)
            ev = {'x': self._point_eval(px, nx, alb, wseed, nk, u_nee, ok, want_dir=False)}
            for l in levels:
                pl, nlv = self._probe_start_rect(P, PID, l, 'S1', u_ab)
                ev[l] = self._point_eval(pl, nlv, alb, wseed, nk, u_nee, ok, want_dir=False)

            def put(name, val):
                bi, bb = acc[name]
                s1 = pixv * 2; s2 = (lav * nblk + bidx) * 2
                v = dr.select(ok, val, mi.Color3f(0.0))
                scatter_add(bi, [(thr[c] * v[c], s1 * 3 + c, ok) for c in range(3)])
                scatter_add(bb, [(thr[c] * v[c], s2 * 3 + c, ok) for c in range(3)])
            _, ddx, rex = ev['x']
            put('c1_pt1', ddx + rex)
            for l in levels:
                _, ddl, rel = ev[l]
                put(f'c1_S{l}', ddl + rel)
                put(f'c1_Ddd{l}', ddx + rel)
            del ev, P, thr, us
        out = {}
        for k, (bi, bb) in acc.items():
            out[k] = {'img': (np.array(bi, np.float64) / spp).reshape(res, res, 2, 3),
                      'blk': (np.array(bb, np.float64) / spp).reshape(nl, nblk, 2, 3), 'n': int(len(sel_all) * K)}
        return out
