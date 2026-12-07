"""WL119B (D01B) experiment-local physical tracer. It imports the unchanged WL119A tracer (tracer_d01: Mitsuba variant / loop-record
settings, Rng, scatter_add, the complete estimator's walk structure, build_table, state rays, source, render_b, masks, reference) and adds:

  * scenes with the biconvex lens (PLY mesh with exact analytic vertex normals) and the new materials of common_b;
  * the patch geometry of lens patches and finer sphere grids (locate / patch_point / frame on a 22-float patch table);
  * camera_b(): the complete estimator Q with the WL119A walk and RNG consumption UNCHANGED (tags consume no random numbers, so a
    WL119A fixture rendered with a WL119A seed reproduces WL119A's buckets) and these extra tags:
      rules      R0, R1, R1x (WL119A definitions) and the diagnostics R1n (a delta interaction on an index-matched dielectric never
                 counts) and Rdt (no delta interaction on a dielectric counts: a contrast rule that puts smooth-dielectric transport into
                 the coupling, in conflict with K owning transmission; never a candidate)
      address    class of each rule's event-2 vertex (1 non-dielectric, 2 dielectric outer surface from outside, 3 dielectric from inside)
      family     exclusive path families F0 none, F1 external reflection only, F2 one entering run without internal reflection,
                 F3 internal reflection (incl. TIR), F4 re-entry (>= 2 entering runs), F4c the controlled re-entry family
                 camera -> entering through-run -> exactly one non-dielectric vertex -> entering through-run -> emitter, F5 rough
      TIR        any total internal reflection on the path (descriptive subset)
      ray counts per rule: rays traced and shadow rays cast while the path can still contribute to that rule's LOW (count <= 2)
    plus optional table readouts at the R1 event-2 vertex (WL119A semantics) and optional records of every R1 event-2 vertex on the
    dielectric outer surface (class 2) for the Stage D probes;
  * probe_reads(): Stage D selectively averaged probes from recorded class-2 reads;
  * build_glass_table(): R1 HIGH tables of the dielectric object's outer-surface cells at any grid level and angular sub-bin level;
  * chain_set(): backward excursion samples of an isolated dielectric object (geometry only) for Stage C;
  * floor_photons(): light-tracing irradiance on a floor window (lens focal metrics).
"""
import math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
D01 = HERE.parent / 'ecro_d01'
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(D01))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402
import tracer_d01 as T0  # noqa: E402  (sets the Mitsuba variant and the loop-record flag exactly as WL119A)

mi, dr = T0.mi, T0.dr
F, U, I32, B_ = T0.F, T0.U, T0.I32, T0.B_
Rng, scatter_add, s32 = T0.Rng, T0.scatter_add, T0.s32
MAXD = T0.MAXD
TWO_PI = 2 * math.pi
PTS = 22                     # floats per patch in the tracer table (common_b.Layout.ptb)

RULES = ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')
NRULE = len(RULES)
R_RDTT = RULES.index('RdtT')
FAMS = ('F0_none', 'F1_ext_refl', 'F2_simple_trans', 'F3p_int_refl', 'F3t_tir', 'F4_reentry', 'F4c_controlled_reentry', 'F5_rough')
NFAM = len(FAMS)
F_F4C = FAMS.index('F4c_controlled_reentry')
FAMRULES = ('R1', 'R1n', 'RdtT', 'RdtA')  # rules with a per-family LOW / HIGH split
NFR = len(FAMRULES)
# bucket layout of camera_b()
B_TOTAL, B_EMITVIS = 0, 1
B_RULE = 2                                # 2 + r * 6 + fam_un * 3 + (ev - 1), r over RULES
B_ADDR = B_RULE + NRULE * 6               # + r * 3 + (class - 1)
B_BCOV = B_ADDR + NRULE * 3               # + (R0 ev - 1)
B_DMED = B_BCOV + 3                       # + (R1 ev - 1)
B_FAM = B_DMED + 3                        # + family (all contributions incl. EMITVIS)
B_FAMRULE = B_FAM + NFAM                  # + (family * NFR + k) * 2 + high, k over FAMRULES, EMITVIS excluded
B_TIR = B_FAMRULE + NFAM * NFR * 2
NBUCK = B_TIR + 1
NRC = 2 * NRULE                           # ray counters: segments per rule, shadow rays per rule


def bucket_names():
    n = [None] * NBUCK
    n[B_TOTAL] = 'total'; n[B_EMITVIS] = 'EMITVIS'
    for r, rn in enumerate(RULES):
        for fam, fn in enumerate(('REACH', 'UNREACH')):
            for ev in range(3):
                n[B_RULE + r * 6 + fam * 3 + ev] = f'{rn}_{fn}_e{ev + 1 if ev < 2 else "3+"}'
        for c in range(3):
            n[B_ADDR + r * 3 + c] = f'{rn}_HIGH_addr{c + 1}'
    for ev in range(3):
        n[B_BCOV + ev] = f'Bcov_R0_e{ev + 1 if ev < 2 else "3+"}'; n[B_DMED + ev] = f'dmed_R1_e{ev + 1 if ev < 2 else "3+"}'
    for f, fn in enumerate(FAMS):
        n[B_FAM + f] = fn
        for k, rn in enumerate(FAMRULES):
            for h, hn in enumerate(('LOW', 'HIGH')):
                n[B_FAMRULE + (f * NFR + k) * 2 + h] = f'{fn}_{rn}_{hn}'
    n[B_TIR] = 'TIR_paths'
    return n


# ------------------------------------------------------------------------------------------------ scenes
def scene_dict(cfg, cam='V0', res=256, spp=64, seed=0, integrator='path', root=None):
    """WL119A scene (tracer_d01.scene_dict semantics: room, object, spherical area lights) with the WL119B object kinds and the lens.
    For WL119A configurations the dictionary equals tracer_d01.scene_dict (same rectangles, sphere / slab, lights, materials)."""
    o = cfg['object']
    camd = cam if isinstance(cam, dict) else None          # a camera dict {'o', 't', 'fov'} (per-light zoom views) or a camera name
    camk = None if camd is not None else cam
    if o['shape'] != 'lens' and o['kind'] in C.MAT and camk in C.CAMERAS:
        return T0.scene_dict(cfg, camk, res, spp, seed, integrator)
    base = dict(cfg); base['object'] = C.none_cfg()
    d = T0.scene_dict(base, camk if camk in C.CAMERAS else None, res, spp, seed, integrator)
    if camd is not None or (camk and camk not in C.CAMERAS):
        c = camd if camd is not None else CB.CAMERAS[camk]
        d['sensor'] = {'type': 'perspective', 'fov': c['fov'],
                       'to_world': mi.ScalarTransform4f.look_at(origin=c['o'], target=c['t'], up=[0, 1, 0]),
                       'sampler': {'type': 'independent', 'sample_count': spp, 'seed': seed},
                       'film': {'type': 'hdrfilm', 'width': res, 'height': res, 'rfilter': {'type': 'box'}, 'pixel_format': 'rgb'}}
    if o['shape'] == 'sphere':
        d['object'] = {'type': 'sphere', 'center': o['c'], 'radius': C.R_SPH, 'bsdf': CB.material(o['kind'])}
    elif o['shape'] == 'slab':
        d['object'] = {'type': 'cube', 'to_world': mi.ScalarTransform4f().translate(o['c']).rotate([0, 1, 0], math.degrees(o['yaw'])).scale(list(C.SLAB_HALF)),
                       'bsdf': CB.material(o['kind'])}
    elif o['shape'] == 'lens':
        ld = root or os.environ.get('D01B_LENS_DIR', str(HERE / '_lens_cache'))
        ply = LB.ensure_ply(ld, o['c'])
        d['object'] = {'type': 'ply', 'filename': str(ply), 'bsdf': CB.material(o['kind'])}
        if cfg.get('plate'):
            d['plate'] = {'type': 'ply', 'filename': str(LB.ensure_plate_ply(ld, o['c'])),
                          'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]}}}
    return d


def reference(cfg, cam, res, spp, seed, integrator, chunk=1024, root=None):
    """Native Mitsuba render (independent physical reference P), as tracer_d01.reference (passes of <= chunk spp, float64 mean)."""
    sc = mi.load_dict(scene_dict(cfg, cam, res, min(spp, chunk), seed, integrator, root=root))
    acc = np.zeros((res, res, 3), np.float64); n = 0
    for k in range(-(-spp // chunk)):
        s = min(chunk, spp - k * chunk)
        acc += s * np.array(mi.render(sc, spp=s, seed=s32(seed * 100003 + k)), np.float64); n += s
    return (acc / n).astype(np.float32)


# ------------------------------------------------------------------------------------------------ context
class Ctx(T0.Ctx):
    """tracer_d01.Ctx with the WL119B scene, layout (lens patches, finer sphere grids) and the extended camera / probe estimators."""

    def __init__(self, cfg, cam='V0', res=256, root=None):
        self.cfg = cfg; self.cam = cam; self.res = res; self.root = root
        self.scene = mi.load_dict(scene_dict(cfg, cam, res, 1, 0, None, root=root))
        self.L = CB.Layout(cfg)
        ptr = {s.id(): s for s in self.scene.shapes()}
        self.rect_ptrs = [mi.ShapePtr(ptr[r[0]]) for r in C.rects()]
        self.has_obj = 'object' in ptr
        self.obj = mi.ShapePtr(ptr['object'] if self.has_obj else ptr['floor'])
        kind = cfg['object']['kind']
        self.obj_diel = self.has_obj and kind in CB.DIEL_KINDS
        self.obj_null = self.has_obj and kind in CB.NULL_KINDS
        self.obj_rough = self.has_obj and kind in CB.ROUGH_DIEL
        self._not_rough = not self.obj_rough            # Python bool (never apply ~ to a Python bool)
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

    # ------------------------------------------------------------------------------------------------ patch geometry
    def frame(self, pid):
        g = lambda k: dr.gather(F, self.PTB, U(pid) * PTS + k)
        return mi.Vector3f(g(9), g(10), g(11)), mi.Vector3f(g(12), g(13), g(14)), mi.Vector3f(g(15), g(16), g(17))

    def lens_face(self, si):
        """0 top cap, 1 bottom cap, 2 rim from the hit primitive index (mesh faces are ordered top, bottom, rim)."""
        pi = si.prim_index
        return dr.select(pi < self.FR_TOP, U(0), dr.select(pi < self.FR_BOT, U(1), U(2)))

    def lens_cell(self, p, surf, level, sub=1):
        """(cell index within the lens at grid level, sub-cell index in a sub x sub grid of it, (u, v) fractions) of points p on face surf."""
        nr, ns, nrim, nb = LB.grid(level)
        q = p - self.LCv
        ph = dr.atan2(q.z, q.x)
        top = dr.eq(surf, 0); rim = dr.eq(surf, 2)
        cc = dr.select(top, self.CTOP, self.CBOT)
        cos_t = dr.clamp(dr.select(top, 1.0, -1.0) * (p.y - cc.y) / LB.R_CURV, -1.0, 1.0)
        u = (1.0 - cos_t) / (1.0 - LB.COS_TMAX)
        a_cap = dr.clamp(u * nr, 0, nr - 1e-4); b_cap = dr.clamp((ph + math.pi) * (ns / TWO_PI), 0, ns - 1e-4)
        a_rim = dr.clamp((q.y / LB.EDGE + 0.5) * nb, 0, nb - 1e-4); b_rim = dr.clamp((ph + math.pi) * (nrim / TWO_PI), 0, nrim - 1e-4)
        a = dr.select(rim, a_rim, a_cap); b = dr.select(rim, b_rim, b_cap)
        i1 = dr.floor(a); i2 = dr.floor(b)
        ncap = nr * ns
        cell = dr.select(rim, U(2 * ncap) + U(i1) * nrim + U(i2), U(surf) * ncap + U(i1) * ns + U(i2))
        su = U(dr.clamp(dr.floor((a - i1) * sub), 0, sub - 1)); sv = U(dr.clamp(dr.floor((b - i2) * sub), 0, sub - 1))
        return cell, su + sv * sub

    def sphere_cell(self, p, level, sub=1):
        snp, snz = C.SPH_NPHI * level, C.SPH_NZ * level
        q = (p - self.SC) * (1.0 / C.R_SPH)
        zz = (q.y + 1.0) * 0.5 * snz; pp = (dr.atan2(q.z, q.x) + math.pi) * (snp / TWO_PI)
        iz = dr.clamp(dr.floor(zz), 0, snz - 1); ip = dr.clamp(dr.floor(pp), 0, snp - 1)
        su = U(dr.clamp(dr.floor((pp - ip) * sub), 0, sub - 1)); sv = U(dr.clamp(dr.floor((zz - iz) * sub), 0, sub - 1))
        return U(ip) + U(snp) * U(iz), su + sv * sub

    def locate(self, si, w, sub=1):
        """(patch id or -1, bin of the world direction w in the patch frame, sub-cell index) as tracer_d01.Ctx.locate, plus lens patches."""
        ri = self.rect_index(si)
        rr = U(dr.maximum(ri, 0))
        gr = lambda k: dr.gather(F, self.RT, rr * 14 + k)
        rel = si.p - mi.Point3f(gr(0), gr(1), gr(2))
        a = (dr.dot(rel, mi.Vector3f(gr(3), gr(4), gr(5))) / gr(9) + 1.0) * 0.5 * gr(11)
        b = (dr.dot(rel, mi.Vector3f(gr(6), gr(7), gr(8))) / gr(10) + 1.0) * 0.5 * gr(12)
        iu = dr.clamp(dr.floor(a), 0, gr(11) - 1); iv = dr.clamp(dr.floor(b), 0, gr(12) - 1)
        ci = U(gr(13) + iu + gr(11) * iv)
        cbase = dr.gather(U, self.CB, ci); lev = F(dr.gather(U, self.CL, ci))
        fa = (a - iu) * lev; fb = (b - iv) * lev
        ku = dr.clamp(dr.floor(fa), 0, lev - 1); kv = dr.clamp(dr.floor(fb), 0, lev - 1)
        pid_r = I32(cbase) + I32(ku + lev * kv)
        su_r = dr.clamp(dr.floor((fa - ku) * sub), 0, sub - 1); sv_r = dr.clamp(dr.floor((fb - kv) * sub), 0, sub - 1)
        on_o = dr.eq(si.shape, self.obj) & self.has_obj
        if self.obj_sphere:
            cs, scs = self.sphere_cell(si.p, self.L.level, sub)
        elif self.obj_lens:
            cs, scs = self.lens_cell(si.p, self.lens_face(si), self.L.level, sub)
        else:
            cs, scs = U(0), U(0)
        has_patches = self.obj_sphere or self.obj_lens
        pid_o = I32(self.L.NRECT) + I32(cs)
        pid = dr.select(ri >= 0, pid_r, dr.select(on_o & has_patches, pid_o, I32(-1)))
        sc = dr.select(ri >= 0, U(su_r) + U(sv_r) * sub, scs)
        t, bv, n = self.frame(U(dr.maximum(pid, 0)))
        return pid, self.bin_of(dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)), sc

    def patch_point(self, pid, a, b):
        """Uniform-area point on patch pid from (a, b) in [0, 1)^2 and its true (analytic) normal: rectangles, sphere cells at the layout
        level, lens cells (caps: uniform in 1 - cos theta and azimuth; rim: uniform in y and azimuth)."""
        g = lambda k: dr.gather(F, self.PTB, U(pid) * PTS + k)
        kind = g(18)
        pr = mi.Point3f(g(0), g(1), g(2)) + a * mi.Vector3f(g(3), g(4), g(5)) + b * mi.Vector3f(g(6), g(7), g(8))
        t, bv, n = self.frame(pid)
        # sphere
        snp, snz = self.L.SNPHI, self.L.SNZ
        yy = (g(20) + b) * (2.0 / snz) - 1.0
        ph = (g(19) + a) * (TWO_PI / snp) - math.pi
        r = dr.safe_sqrt(1.0 - yy * yy)
        ns_ = mi.Vector3f(r * dr.cos(ph), yy, r * dr.sin(ph))
        p_s = self.SC + C.R_SPH * ns_
        # lens
        nr, nsec, nrim, nb = LB.grid(self.L.level)
        surf = g(21)
        top = dr.eq(surf, 0.0); rim = dr.eq(surf, 2.0)
        u = (g(19) + a) / nr
        cos_t = 1.0 - u * (1.0 - LB.COS_TMAX); sin_t = dr.safe_sqrt(1.0 - cos_t * cos_t)
        phc = (g(20) + b) * (TWO_PI / nsec) - math.pi
        sg = dr.select(top, 1.0, -1.0)
        ncap = mi.Vector3f(sin_t * dr.cos(phc), sg * cos_t, sin_t * dr.sin(phc))
        p_cap = dr.select(top, self.CTOP, self.CBOT) + LB.R_CURV * ncap
        yr = ((g(19) + a) / nb - 0.5) * LB.EDGE
        phr = (g(20) + b) * (TWO_PI / nrim) - math.pi
        nrim_v = mi.Vector3f(dr.cos(phr), 0.0, dr.sin(phr))
        p_rim = self.LCv + mi.Vector3f(LB.R_AP * dr.cos(phr), yr, LB.R_AP * dr.sin(phr))
        p_l = dr.select(rim, p_rim, p_cap); n_l = dr.select(rim, nrim_v, ncap)
        is_s = dr.eq(kind, 1.0); is_l = dr.eq(kind, 2.0)
        p = dr.select(is_s, p_s, dr.select(is_l, p_l, pr))
        nn = dr.select(is_s, ns_, dr.select(is_l, n_l, n))
        return p, nn

    def through_floor(self):
        """For lens views: the floor point reached by each pixel-centre ray that first hits the lens when only the refracted branch is
        followed (entry and exit refraction forced; deterministic; at most 8 interactions), NaN otherwise. Used for the through-lens ROIs
        (the image of the focal spot / annulus seen through the lens)."""
        res = self.res; n = res * res; idx = dr.arange(U, n)
        px = mi.Point2f(F(idx % res) + 0.5, F(idx // res) + 0.5) / res
        ray, _ = self.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        ctx = mi.BSDFContext()
        si = self.scene.ray_intersect(ray)
        on_l = si.is_valid() & dr.eq(si.shape, self.obj)
        active = B_(on_l)
        # the hit that ends each lane's chain (first non-lens hit after the lens) is recorded when the lane leaves the lens: a masked
        # ray_intersect returns an invalid interaction for inactive lanes, so the final `si` must not be read after the loop
        landed = B_(False); px_, py_, pz_ = F(0.0), F(0.0), F(0.0)
        for _ in range(8):
            bsdf = si.bsdf(ray)
            bs, bw = bsdf.sample(ctx, si, F(0.9999999), mi.Point2f(0.5), active)   # sample1 ~ 1 selects transmission (XDT test convention)
            ray = si.spawn_ray(si.to_world(bs.wo))
            si = self.scene.ray_intersect(ray, active)
            on_obj = si.is_valid() & dr.eq(si.shape, self.obj)
            out = active & ~on_obj
            fl_now = out & si.is_valid() & dr.eq(self.rect_index(si), 0)
            landed |= fl_now
            px_ = dr.select(fl_now, si.p.x, px_); py_ = dr.select(fl_now, si.p.y, py_); pz_ = dr.select(fl_now, si.p.z, pz_)
            active &= on_obj
            dr.schedule(si, ray, active, landed, px_, py_, pz_); dr.eval()
            if not dr.any(active):
                break
        dr.eval(landed, px_, py_, pz_); dr.sync_thread()
        f = np.asarray(landed, bool) & np.asarray(on_l, bool)
        P = np.stack([np.asarray(px_), np.asarray(py_), np.asarray(pz_)], 1).astype(np.float64)
        P[~f] = np.nan
        return P.reshape(res, res, 3)

    def obj_normal(self, p, surf=None):
        """True outward normal of the object at points p on its surface (sphere; lens face given by surf)."""
        if self.obj_sphere:
            return dr.normalize(p - self.SC)
        top = dr.eq(surf, 0); rim = dr.eq(surf, 2)
        ncap = dr.normalize(p - dr.select(top, self.CTOP, self.CBOT))
        q = p - self.LCv
        nrim = dr.normalize(mi.Vector3f(q.x, 0.0, q.z))
        return dr.select(rim, nrim, ncap)

    # ------------------------------------------------------------------------------------------------ camera decomposition (Q + tags)
    def camera_b(self, spp, seed, tables=None, read_rule='R1', record=None, roi_masks=None, roi_buckets=None, launch_blocks=None, chunk=32):
        """Per-pixel mean contributions [res, res, NBUCK, 3] (float64), ray counters [res, res, NRC] (float64, per sample) and:
          tables      table readouts at the event-2 vertex of read_rule (WL119A semantics for R1; 'R1n' reads at the R1n event-2 vertex,
                      never on an index-matched object): [res, res, n_tables, 2, 3] split by the x2 class (0 non-dielectric, 1 dielectric
                      outer surface) + per-table miss fraction (patch-less or back-face reads);
          record      None, 'c2' or 'c12': records of every R1 event-2 vertex on the dielectric outer surface (class 2) and, with 'c12',
                      also on a stationary rectangle (class 1): dict of numpy arrays pix, launch, cls (1 / 2), thr [n, 3], p [n, 3],
                      w [n, 3] (from x2 back towards x1), surf (lens face), zneg (w below the coarse patch-centre horizon), pid (patch);
          roi_masks   {name: bool [res, res]} with roi_buckets (list of bucket ids): per-launch ROI sums [n_launch, n_roi, n_bk, 3] for
                      launch-level jackknife standard errors;
          launch_blocks list of bucket ids: per-launch 8 x 8-block sums [n_launch, n_blocks, n_bk, 3] of those buckets and, with tables,
                      of the table readouts [n_launch, n_blocks, n_tables, 2, 3] (launch-level jackknife of the block metric).
        The walk, its random-number consumption and the WL119A tags are those of tracer_d01.Ctx.camera / _walk_with_thr."""
        res = self.res; n_pix = res * res
        acc = np.zeros((n_pix * NBUCK, 3), np.float64)
        accr = np.zeros((n_pix, NRC), np.float64)
        nt = len(tables) if tables else 0
        acc_r = np.zeros((n_pix * max(nt, 1) * 2, 3), np.float64); miss = np.zeros(max(nt, 1))
        Tf = [F(np.ascontiguousarray(t['T'], np.float32).ravel()) for t in tables] if tables else []
        for t, T in zip(tables or [], Tf):
            self._check_table(t)
        rr = RULES.index(read_rule)
        recs = []; lroi = []; lblk = []; lrdb = []
        nbs = res // 8
        rmask = None
        if roi_masks:
            rnames = list(roi_masks); rmask = np.stack([np.asarray(roi_masks[k], bool).ravel() for k in rnames])
        done = 0; launch = 0
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            sampler = Rng(seed * 1000003 + launch, n)
            idx = dr.arange(U, n); pix = idx // b
            px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
            ray, _ = self.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
            buf = dr.zeros(F, n_pix * NBUCK * 3)
            bufr = dr.zeros(F, n_pix * max(nt, 1) * 2 * 3); bufm = dr.zeros(F, max(nt, 1))
            dr.eval(buf, bufr, bufm)
            st = self.init_state_b(n)
            self._walk_b(sampler, ray, st, pix, buf, tables, Tf, bufr, bufm, nt, record, rr)
            lb = np.array(buf, np.float64).reshape(n_pix, NBUCK, 3)
            acc += lb.reshape(-1, 3)
            if rmask is not None:
                lroi.append(np.einsum('rp,pbc->rbc', rmask.astype(np.float64), lb[:, roi_buckets, :]))
            if launch_blocks is not None:
                x = lb[:, launch_blocks, :].reshape(nbs, 8, nbs, 8, len(launch_blocks), 3).sum((1, 3))
                lblk.append(x.reshape(nbs * nbs, len(launch_blocks), 3).astype(np.float32))
                if nt:
                    y = np.array(bufr, np.float64).reshape(nbs, 8, nbs, 8, nt, 2, 3).sum((1, 3))
                    lrdb.append(y.reshape(nbs * nbs, nt, 2, 3).astype(np.float32))
            pixh = np.asarray(pix)
            for k in range(NRC):
                accr[:, k] += np.bincount(pixh, weights=np.asarray(st['rc'][k], np.float64), minlength=n_pix)
            if nt:
                acc_r += np.array(bufr, np.float64).reshape(-1, 3); miss += np.array(bufm, np.float64)
            if record:
                fl = np.asarray(st['rec_c'], np.int64)
                sel = np.nonzero(fl > 0)[0]
                if len(sel):
                    g3 = lambda v: np.stack([np.asarray(v.x)[sel], np.asarray(v.y)[sel], np.asarray(v.z)[sel]], 1)
                    thr = np.stack([np.asarray(st['rec_thr'][c])[sel] for c in range(3)], 1)
                    recs.append({'pix': pixh[sel].astype(np.int64), 'launch': np.full(len(sel), launch, np.int32), 'cls': fl[sel].astype(np.int8),
                                 'thr': thr.astype(np.float32), 'p': g3(st['rec_p']).astype(np.float32), 'w': g3(st['rec_w']).astype(np.float32),
                                 'surf': np.asarray(st['rec_s'])[sel].astype(np.int8), 'zneg': np.asarray(st['rec_zn'], bool)[sel],
                                 'pid': np.asarray(st['rec_pid'])[sel].astype(np.int32)})
            done += b; launch += 1
            del buf, bufr, sampler, st
        out = {'dec': (acc / spp).reshape(res, res, NBUCK, 3), 'rc': (accr / spp).reshape(res, res, NRC), 'n_launch': launch,
               'launch_spp': [min(chunk, spp - k * chunk) for k in range(launch)]}
        if nt:
            out['rd'] = (acc_r / spp).reshape(res, res, nt, 2, 3); out['miss'] = miss / (spp * n_pix)
        if record:
            keys = ('pix', 'launch', 'cls', 'thr', 'p', 'w', 'surf', 'zneg', 'pid')
            out['reads'] = {k: np.concatenate([r[k] for r in recs]) if recs else np.zeros((0, 3) if k in ('thr', 'p', 'w') else (0,)) for k in keys}
            out['reads']['spp'] = spp
        if rmask is not None:
            out['launch_roi'] = np.stack(lroi); out['roi_names'] = rnames
        if launch_blocks is not None:
            out['launch_blk'] = np.stack(lblk)
            if nt:
                out['launch_rd_blk'] = np.stack(lrdb)
        return out

    def _check_table(self, spec):
        """Length assertion of a table spec against this context's layout (no silent mis-indexing of a table of another layout)."""
        sub = spec.get('sub', 1); lev = spec.get('level', self.L.level); m = spec.get('m', 1)
        nobj = 0
        if self.obj_sphere:
            nobj = C.SPH_NPHI * C.SPH_NZ * lev * lev
        elif self.obj_lens:
            nobj = LB.n_patches(lev)
        if spec.get('room_only'):
            nobj = 0
        want = (self.L.NRECT + nobj) * sub * sub * C.NB * m * 3
        got = int(np.asarray(spec['T']).size)
        assert got == want, f'table length {got} != layout {want} (level {lev}, sub {sub}, m {m})'

    @staticmethod
    def init_state_b(n):
        z = lambda: U(0)
        st = {'ev': [z() for _ in range(NRULE)], 'a': [z() for _ in range(NRULE)], 'dmed': B_(False), 'bcov': B_(True),
              'prev_si': dr.zeros(mi.SurfaceInteraction3f), 'prev_pdf': F(1.0), 'prev_delta': B_(True), 'first': B_(True),
              'prev_obj_delta': B_(False), 'prev_obj': B_(False), 'all_delta': B_(True),
              'nent': U(0), 'intr': B_(False), 'tir': B_(False), 'extr': B_(False), 'rough': B_(False), 'c4': U(0),
              'rc': [dr.zeros(F, n) for _ in range(NRC)],
              'rec_c': dr.zeros(U, n), 'rec_p': dr.zeros(mi.Point3f, n), 'rec_w': dr.zeros(mi.Vector3f, n),
              'rec_thr': dr.zeros(mi.Color3f, n), 'rec_s': dr.zeros(U, n), 'rec_zn': dr.zeros(mi.Bool, n), 'rec_pid': dr.zeros(I32, n)}
        return st

    def _family(self, st):
        """Exclusive path family index (FAMS order) from the path state; F4c is decided at the emitter hit (c4 == 5)."""
        f = dr.select(st['extr'], U(1), U(0))
        f = dr.select(dr.eq(st['nent'], 1), U(2), f)
        f = dr.select(st['intr'] & (st['nent'] >= 1), U(3), f)
        f = dr.select(st['intr'] & st['tir'] & (st['nent'] >= 1), U(4), f)
        f = dr.select(st['nent'] >= 2, U(5), f)
        return dr.select(st['rough'], U(7), f)

    def _walk_b(self, sampler, ray, st, pix, buf, tables, Tf, bufr, bufm, nt, record, rr=1):
        scene = self.scene; ctx = mi.BSDFContext(); active = B_(True); thr = mi.Spectrum(1.0)

        def contrib(val, fam_un, mask, emitter_hit, bcov_extra, c4_hit):
            items = []

            def put(bk, v, msk):
                base = (pix * NBUCK + bk) * 3
                for c in range(3):
                    items.append((v[c], base + c, msk))
            val = dr.select(mask, val, 0.0)
            direct = st['all_delta'] & mask & emitter_hit
            m = mask & ~direct
            put(U(B_TOTAL), val, mask)
            put(U(B_EMITVIS), val, direct)
            fu = U(dr.select(fam_un, 1, 0))
            evs = [dr.minimum(dr.maximum(e, 1), 3) - 1 for e in st['ev']]
            for r in range(NRULE):
                put(U(B_RULE + r * 6) + fu * 3 + evs[r], val, m)
                hm = m & dr.eq(evs[r], 2) & (st['a'][r] > 0)
                put(U(B_ADDR + r * 3) + dr.maximum(st['a'][r], 1) - 1, val, hm)
            bc = st['bcov'] & ~fam_un & m
            if bcov_extra is not None:
                bc &= bcov_extra
            put(U(B_BCOV) + evs[0], val, bc)
            put(U(B_DMED) + evs[1], val, m & st['dmed'])
            fam = self._family(st)
            if c4_hit:
                fam = dr.select(dr.eq(st['c4'], 5) & ~st['rough'], U(F_F4C), fam)
            put(U(B_FAM) + fam, val, mask)
            for k, rn in enumerate(FAMRULES):
                r = RULES.index(rn)
                hi = U(dr.select(evs[r] >= 2, 1, 0))
                put(U(B_FAMRULE) + (fam * NFR + k) * 2 + hi, val, m)
            put(U(B_TIR), val, mask & st['tir'])
            scatter_add(buf, items)

        for depth in range(MAXD):
            for r in range(NRULE):
                st['rc'][r] = st['rc'][r] + dr.select(active & (st['ev'][r] <= 2), 1.0, 0.0)
            si = scene.ray_intersect(ray, active)
            em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
            ds = mi.DirectionSample3f(scene, si, st['prev_si'])
            pdf_l = scene.pdf_emitter_direction(st['prev_si'], ds, ~st['prev_delta'] & ~st['first'])
            w_b = dr.select(st['prev_delta'] | st['first'], 1.0, st['prev_pdf'] / dr.maximum(st['prev_pdf'] + pdf_l, 1e-30))
            contrib(thr * em.eval(si, hit_em) * w_b, st['prev_delta'], hit_em, True, None, True)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            on_obj = dr.eq(si.shape, self.obj) & self.obj_diel
            front = si.wi.z > 1e-6
            dobj = is_delta & on_obj
            # RULES order: R0, R1, R1x, R1n, RdtT (pre-sample: every delta interaction on the object is provisionally free; an external
            # delta reflection is counted after the sample below), RdtA
            merges = [B_(False),
                      dobj & st['prev_obj_delta'],
                      on_obj & st['prev_obj'],
                      (dobj & st['prev_obj_delta']) | (dobj & self.obj_null),
                      dobj,
                      dobj]
            cls = dr.select(~on_obj, U(1), dr.select(front, U(2), U(3)))
            for r in range(NRULE):
                newv = active & ~merges[r]
                st['ev'][r] = dr.select(newv, st['ev'][r] + 1, st['ev'][r])
                st['a'][r] = dr.select(newv & dr.eq(st['ev'][r], 2), cls, st['a'][r])
            st['dmed'] = st['dmed'] | (active & on_obj)
            newr = active & ~merges[rr]
            at2 = newr & dr.eq(st['ev'][rr], 2)
            if nt:
                for k, (t, T) in enumerate(zip(tables, Tf)):
                    cell, pid = self._lookup(si, -ray.d, t)
                    ok = at2 & (pid >= 0)
                    bad = at2 & ((pid < 0) | dr.eq(st['a'][rr], 3))
                    ok &= ~bad
                    slot = (pix * nt + k) * 2 + dr.select(dr.eq(st['a'][rr], 2), U(1), U(0))
                    scatter_add(bufr, [(thr[c] * dr.gather(F, T, cell * 3 + c, ok), slot * 3 + c, ok) for c in range(3)])
                    scatter_add(bufm, [(F(1.0), U(k), bad)])
            if record:
                new1 = active & ~merges[1]
                at2r = new1 & dr.eq(st['ev'][1], 2)
                c2 = at2r & dr.eq(st['a'][1], 2)
                ri = self.rect_index(si)
                c1 = at2r & dr.eq(st['a'][1], 1) & (ri >= 0) if record == 'c12' else B_(False)
                rc_ = c2 | c1
                st['rec_c'] = dr.select(c2, U(2), dr.select(c1, U(1), st['rec_c']))
                st['rec_p'] = dr.select(rc_, si.p, st['rec_p']); st['rec_w'] = dr.select(rc_, -ray.d, st['rec_w'])
                st['rec_thr'] = dr.select(rc_, thr, st['rec_thr'])
                pid_c, _, _ = self.locate(si, -ray.d, 1)
                st['rec_pid'] = dr.select(rc_, pid_c, st['rec_pid'])
                tz, bz, nz = self.frame(U(dr.maximum(pid_c, 0)))
                st['rec_zn'] = dr.select(rc_, dr.dot(-ray.d, nz) < 0.0, st['rec_zn'])
                if self.obj_lens:
                    st['rec_s'] = dr.select(rc_, self.lens_face(si), st['rec_s'])
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            wo_l = si.to_local(dsn.d)
            fv, pdf_b = bsdf.eval_pdf(ctx, si, wo_l, act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            nee_front = front & (wo_l.z > 1e-6)
            nee_ok = act_nee & (dsn.pdf > 0)
            for r in range(NRULE):
                st['rc'][NRULE + r] = st['rc'][NRULE + r] + dr.select(nee_ok & (st['ev'][r] <= 2), 1.0, 0.0)
            contrib(thr * fv * emw * w_l, B_(False), nee_ok, False, nee_front, False)
            bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            # path-family state and the post-sample RdtT increment (no random numbers)
            refl = (bs.wo.z * si.wi.z) > 0
            ent = active & on_obj & front & ~refl
            ext = active & on_obj & ~front & ~refl
            irf = active & on_obj & ~front & refl
            xrf = active & dobj & front & refl                     # external delta reflection: an event under RdtT
            st['ev'][R_RDTT] = dr.select(xrf, st['ev'][R_RDTT] + 1, st['ev'][R_RDTT])
            st['a'][R_RDTT] = dr.select(xrf & dr.eq(st['ev'][R_RDTT], 2), U(2), st['a'][R_RDTT])
            st['nent'] = dr.select(ent & self._not_rough, st['nent'] + 1, st['nent'])
            st['intr'] = st['intr'] | (irf & self._not_rough)
            st['tir'] = st['tir'] | (irf & sd & (bs.pdf > 0.999999))
            st['extr'] = st['extr'] | (active & on_obj & front & refl & self._not_rough)
            st['rough'] = st['rough'] | (active & on_obj & self.obj_rough)
            c4 = st['c4']
            n4 = dr.select(dr.eq(c4, 0), dr.select(ent & sd, U(1), U(9)), U(9))
            n4 = dr.select(dr.eq(c4, 1), dr.select(ext & sd, U(2), U(9)), n4)
            n4 = dr.select(dr.eq(c4, 2), dr.select(~on_obj, U(3), U(9)), n4)
            n4 = dr.select(dr.eq(c4, 3), dr.select(ent & sd, U(4), U(9)), n4)
            n4 = dr.select(dr.eq(c4, 4), dr.select(ext & sd, U(5), U(9)), n4)
            st['c4'] = dr.select(active, n4, c4)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0))
            st['bcov'] = st['bcov'] & front & (bs.wo.z > 1e-6)
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj; st['prev_obj'] = on_obj
            st['all_delta'] = st['all_delta'] & sd
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, st['dmed'], st['bcov'], st['prev_si'], st['prev_pdf'], st['prev_delta'], st['prev_obj_delta'],
                        st['prev_obj'], st['all_delta'], st['nent'], st['intr'], st['tir'], st['extr'], st['rough'], st['c4'],
                        *st['ev'], *st['a'], *st['rc'])
            if record:
                dr.schedule(st['rec_c'], st['rec_p'], st['rec_w'], st['rec_thr'], st['rec_s'], st['rec_zn'], st['rec_pid'])
            dr.eval()
            if not dr.any(active):
                break

    def _frame_table(self, level):
        """Per-cell patch-centre frames (t, b, n) of the object grid at `level`, from common_b.Layout / lens_b.patches (numpy, the
        same float64 formulas as the WL119A Layout), as a flat Dr.Jit array [ncell * 9] (gathered by cell index)."""
        if not hasattr(self, '_ftab'):
            self._ftab = {}
        if level not in self._ftab:
            if self.obj_sphere:
                cfg = dict(self.cfg); cfg['layout'] = {v: k for k, v in CB.SPH_LEVELS.items()}[level]
                Lv = CB.Layout(cfg); sl = slice(Lv.NRECT, Lv.N)
                arr = np.concatenate([Lv.PT[sl], Lv.PB[sl], Lv.PN[sl]], 1)
            else:
                P = LB.patches(self.L.LC, level)
                arr = np.array([np.concatenate([q['t'], q['b'], q['n']]) for q in P])
            self._ftab[level] = F(arr.astype(np.float32).ravel())
        return self._ftab[level]

    def _cell_frame(self, cell, level):
        T = self._frame_table(level)
        g = lambda q: dr.gather(F, T, U(cell) * 9 + q)
        return mi.Vector3f(g(0), g(1), g(2)), mi.Vector3f(g(3), g(4), g(5)), mi.Vector3f(g(6), g(7), g(8))

    def _lookup(self, si, w, spec):
        """Flat (cell, bin[, sub-bin]) index of the table spec at the hit si for the outgoing direction w, and the patch id (-1 = no
        patch). spec: {'sub': s (uniform s x s sub-cells of every patch; WL119A 'sub4' tables), 'level': object grid level of the table
        (default: this context's layout level), 'm': angular sub-bins per ECRO bin (k x k; default 1)}. Rectangle patches use the WL119A
        lookup; object cells use the table's own level and that cell's patch-centre frame. Index = (cell * s^2 + subcell) * 64 m + bin * m
        + sub-bin, the layout of build_table (m = 1) and build_glass_table (object rows) tables."""
        sub = spec.get('sub', 1); lev = spec.get('level', self.L.level); m = spec.get('m', 1); k = int(round(math.sqrt(m)))
        pid_r, bn_r, sc_r = self.locate(si, w, sub)
        is_rect = (pid_r >= 0) & (pid_r < self.L.NRECT)
        idx_r = (U(dr.maximum(pid_r, 0)) * (sub * sub) + sc_r) * (C.NB * m) + bn_r * m
        if not (self.obj_sphere or self.obj_lens) or spec.get('room_only'):
            return idx_r, dr.select(is_rect, pid_r, I32(-1))
        on_o = dr.eq(si.shape, self.obj) & self.has_obj
        surf = self.lens_face(si) if self.obj_lens else U(0)
        if self.obj_sphere:
            cell, scell = self.sphere_cell(si.p, lev, sub)
        else:
            cell, scell = self.lens_cell(si.p, surf, lev, sub)
        t, bv, n = self._cell_frame(cell, lev)
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
        zb = U(dr.clamp(dr.floor(z * C.NZ * k), 0, C.NZ * k - 1))
        pb = U(dr.clamp(dr.floor((dr.atan2(y, x) + math.pi) * (C.NPHI * k / TWO_PI)), 0, C.NPHI * k - 1))
        bn = (zb // k) * C.NPHI + (pb // k); sb = (zb % k) * k + (pb % k)
        idx_o = ((U(self.L.NRECT) + cell) * (sub * sub) + scell) * (C.NB * m) + bn * m + sb
        pid = dr.select(is_rect, pid_r, dr.select(on_o, I32(self.L.NRECT) + I32(cell), I32(-1)))
        return dr.select(is_rect, idx_r, idx_o), pid

    # ------------------------------------------------------------------------------------------------ Stage D probes
    def _cell_frame_and_sample(self, p, surf, level, u1, u2, exact_point):
        """Layout-level cell of points p on the object: its patch-centre frame (t, b, n), and a point (p if exact_point else uniform in
        the cell from u1, u2) with its true normal."""
        if self.obj_sphere:
            snp, snz = C.SPH_NPHI * level, C.SPH_NZ * level
            q = (p - self.SC) * (1.0 / C.R_SPH)
            iz = dr.clamp(dr.floor((q.y + 1.0) * 0.5 * snz), 0, snz - 1)
            ip = dr.clamp(dr.floor((dr.atan2(q.z, q.x) + math.pi) * (snp / TWO_PI)), 0, snp - 1)
            zc = (iz + 0.5) * (2.0 / snz) - 1.0; phc = (ip + 0.5) * (TWO_PI / snp) - math.pi
            rc_ = dr.safe_sqrt(1.0 - zc * zc)
            n = mi.Vector3f(rc_ * dr.cos(phc), zc, rc_ * dr.sin(phc))
            yy = (iz + u2) * (2.0 / snz) - 1.0; ph = (ip + u1) * (TWO_PI / snp) - math.pi
            r = dr.safe_sqrt(1.0 - yy * yy)
            nn = mi.Vector3f(r * dr.cos(ph), yy, r * dr.sin(ph))
            ps = self.SC + C.R_SPH * nn
        else:
            nr, ns, nrim, nb = LB.grid(level)
            q = p - self.LCv
            ph0 = dr.atan2(q.z, q.x)
            top = dr.eq(surf, 0); rim = dr.eq(surf, 2)
            cc = dr.select(top, self.CTOP, self.CBOT); sg = dr.select(top, 1.0, -1.0)
            cos_t = dr.clamp(sg * (p.y - cc.y) / LB.R_CURV, -1.0, 1.0)
            ir = dr.clamp(dr.floor((1.0 - cos_t) / (1.0 - LB.COS_TMAX) * nr), 0, nr - 1)
            js = dr.clamp(dr.floor((ph0 + math.pi) * (ns / TWO_PI)), 0, ns - 1)
            ib = dr.clamp(dr.floor((q.y / LB.EDGE + 0.5) * nb), 0, nb - 1)
            jr = dr.clamp(dr.floor((ph0 + math.pi) * (nrim / TWO_PI)), 0, nrim - 1)
            # centre normals
            uc = (ir + 0.5) / nr; ctc = 1.0 - uc * (1.0 - LB.COS_TMAX); stc = dr.safe_sqrt(1.0 - ctc * ctc); phc = (js + 0.5) * (TWO_PI / ns) - math.pi
            ncap_c = mi.Vector3f(stc * dr.cos(phc), sg * ctc, stc * dr.sin(phc))
            phr = (jr + 0.5) * (TWO_PI / nrim) - math.pi
            nrim_c = mi.Vector3f(dr.cos(phr), 0.0, dr.sin(phr))
            n = dr.select(rim, nrim_c, ncap_c)
            # uniform point in the cell
            u = (ir + u1) / nr; ct = 1.0 - u * (1.0 - LB.COS_TMAX); stt = dr.safe_sqrt(1.0 - ct * ct); ph = (js + u2) * (TWO_PI / ns) - math.pi
            ncap = mi.Vector3f(stt * dr.cos(ph), sg * ct, stt * dr.sin(ph))
            pcap = cc + LB.R_CURV * ncap
            yr = ((ib + u1) / nb - 0.5) * LB.EDGE; phr2 = (jr + u2) * (TWO_PI / nrim) - math.pi
            nrim_p = mi.Vector3f(dr.cos(phr2), 0.0, dr.sin(phr2))
            prim = self.LCv + mi.Vector3f(LB.R_AP * dr.cos(phr2), yr, LB.R_AP * dr.sin(phr2))
            ps = dr.select(rim, prim, pcap); nn = dr.select(rim, nrim_p, ncap)
        cell = self.sphere_cell(p, level)[0] if self.obj_sphere else self.lens_cell(p, surf, level)[0]
        fr = self._cell_frame(cell, level)
        if exact_point:
            ps = p; nn = self.obj_normal(p, surf)
        return fr, ps, nn

    @staticmethod
    def _dir_in_subbin(fr, w, m, u1, u2, exact_dir):
        """Direction uniform (solid angle) in the sub-bin (m = k * k sub-bins per ECRO bin: k in z, k in azimuth) of w in frame fr."""
        if exact_dir:
            return w
        t, bv, n = fr
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)
        k = int(round(math.sqrt(m)))
        zb = dr.clamp(dr.floor(z * C.NZ * k), 0, C.NZ * k - 1)
        pb = dr.clamp(dr.floor((dr.atan2(y, x) + math.pi) * (C.NPHI * k / TWO_PI)), 0, C.NPHI * k - 1)
        zz = (zb + u1) / (C.NZ * k); ph = (pb + u2) * (TWO_PI / (C.NPHI * k)) - math.pi
        r = dr.safe_sqrt(1.0 - zz * zz)
        return t * (r * dr.cos(ph)) + bv * (r * dr.sin(ph)) + n * zz

    def probe_reads(self, reads, variants, seed, K=1, rounds=8, tries=8, chunk_reads=1 << 17, nblk=None):
        """Stage D probes from recorded event-2 reads (camera_b(record='c2' / 'c12')).
        variants: list of (name, level, m, mode, cls) with cls 2 (dielectric outer-surface reads) or 1 (stationary-rectangle reads) and
          cls 2 modes: 'pt'  exact point x2, exact direction w;
                       'S'   uniform point in the object cell of `level` containing x2, exact w;
                       'A'   exact x2, direction uniform in the (sub-)bin (m = k x k per ECRO bin) of w in that cell's patch-centre frame;
                       'Aloc' exact x2, the same bins taken in a frame about the TRUE normal at x2 (frame / clamping control);
                       'SA'  both averaged (an estimate of the table at (level, m));
          cls 1 modes: 'pt1' exact point, 'S1' uniform point in the rectangle patch (level 1 = 25 cm) or its level x level sub-cell.
        Every probe is a complete R1 HIGH estimate of the outgoing radiance at its (point, direction) (probe events >= 2; Lambert cells:
        the isotropic cosine-gather estimator of build_table), multiplied by the read's throughput. Invalid (point, direction) draws are
        rejected under the table validity rule (outer side of the true normal and the observer ray returns to the point), with `rounds` x
        `tries` candidate draws (an exhausted read scores 0, as a table slot with no valid sample; the exhaustion rate is returned).
        Common random numbers: every variant uses the same candidate and walk random streams per (read, sample), so differences between
        variants have low variance. K samples per read (weight 1 / K).
        Returns per variant: image [res, res, 2, 3] (sum over reads / spp; slot 0 / 1 = first glass lobe reflection / transmission, Lambert
        reads in slot 0), per-launch 8 x 8-block sums [n_launch, n_blocks, 2, 3], and the exhaustion fraction."""
        res = self.res; n_pix = res * res; bs_ = 8; nb_side = res // bs_; nblk = nb_side * nb_side
        nrd = len(reads['pix']); spp = reads.get('spp', 1)
        nl = int(reads['launch'].max()) + 1 if nrd else 1
        out = {}
        for vi, (name, level, m, mode, cls) in enumerate(variants):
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
                    nt_ = len(todo) * tries
                    # common candidate stream: depends only on (seed, chunk, round, lane), not on the variant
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
                # walk: common stream per (read, sample) lane, identical for every variant
                sampler = Rng(seed * 7919 + 50021 + (c0 // chunk_reads) * 131, nk)
                pp = mi.Point3f(*[F(chosen_p[:, k]) for k in range(3)]); ww = mi.Vector3f(*[F(chosen_w[:, k]) for k in range(3)])
                act = B_(okk)
                pixv = U(g('pix').astype(np.uint32)); lav = U(g('launch').astype(np.uint32))
                bidx = (pixv // res // bs_) * nb_side + (pixv % res) // bs_
                thr = mi.Color3f(*[F(g('thr')[:, k] / K) for k in range(3)])
                bufi = dr.zeros(F, n_pix * 2 * 3); bufb = dr.zeros(F, nl * nblk * 2 * 3); dr.eval(bufi, bufb)
                if cls == 2:
                    st = self.init_state(nk); st['lobe'] = U(0)

                    def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                        mm = mask & (st_['ev1'] >= 2)
                        v = dr.select(mm, val, 0.0)
                        s1 = pixv * 2 + st_['lobe']; s2 = (lav * nblk + bidx) * 2 + st_['lobe']
                        scatter_add(bufi, [(thr[c] * v[c], s1 * 3 + c, mm) for c in range(3)])
                        scatter_add(bufb, [(thr[c] * v[c], s2 * 3 + c, mm) for c in range(3)])
                    self._walk_probe(sampler, mi.Ray3f(pp + ww * 2e-3, -ww), st, oc, active=act)
                else:
                    # Lambert estimator of build_table at the probe point: cosine gather about the rectangle normal, throughput = albedo,
                    # the point is probe event 1 (camera event 2); HIGH = probe events >= 2
                    fr = mi.Frame3f(ww)
                    wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                    si0 = dr.zeros(mi.SurfaceInteraction3f, nk); si0.p = pp; si0.n = ww
                    pid_l = U(dr.maximum(I32(g('pid').astype(np.int32)), 0))
                    alb = self._albedo_of_patch(pid_l)
                    st = self.init_state(nk, ev_start=1, first=False, prev_delta=True); st['prev_si'] = si0

                    def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                        mm = mask & (st_['ev1'] >= 2)
                        v = dr.select(mm, val, 0.0)
                        s1 = pixv * 2; s2 = (lav * nblk + bidx) * 2
                        scatter_add(bufi, [(thr[c] * v[c], s1 * 3 + c, mm) for c in range(3)])
                        scatter_add(bufb, [(thr[c] * v[c], s2 * 3 + c, mm) for c in range(3)])
                    self._walk_from(sampler, mi.Ray3f(pp + ww * 1e-4, fr.to_world(wl)), mi.Spectrum(alb), st, oc, active=act)
                img += np.array(bufi, np.float64).reshape(-1, 3); blk += np.array(bufb, np.float64).reshape(-1, 3)
                del bufi, bufb, sampler, st, pp, ww, act, thr, P0, W0, S0, PID
            out[name] = {'img': (img / spp).reshape(res, res, 2, 3), 'blk': (blk / spp).reshape(nl, nblk, 2, 3),
                         'exhausted': exhausted / max(nsel, 1), 'n': int(nsel)}
        return out

    def _probe_start_obj(self, P, W, S, level, m, mode, u):
        """(point, true normal, direction) of an object-surface probe of `mode` at grid `level` with m sub-bins."""
        exact_p = mode in ('pt', 'A', 'Aloc')
        fr, ps, nn = self._cell_frame_and_sample(P, S, level, u[0], u[1], exact_point=exact_p)
        if mode == 'Aloc':
            n = self.obj_normal(P, S)
            ax_x = dr.abs(n.x) <= dr.minimum(dr.abs(n.y), dr.abs(n.z))
            ax_y = ~ax_x & (dr.abs(n.y) <= dr.abs(n.z))
            ax = dr.select(ax_x, mi.Vector3f(1, 0, 0), dr.select(ax_y, mi.Vector3f(0, 1, 0), mi.Vector3f(0, 0, 1)))
            t = dr.normalize(ax - n * dr.dot(ax, n)); fr = (t, dr.cross(n, t), n)
        wd = self._dir_in_subbin(fr, W, m, u[2], u[3], exact_dir=mode in ('pt', 'S'))
        return ps, nn, wd

    def _probe_start_rect(self, P, PID, level, mode, u):
        """(point, rectangle normal) of a stationary-rectangle probe: the exact read point ('pt1') or a uniform point in the read's
        rectangle patch ('S1', level 1 = the 25 cm patch) or in its level x level sub-cell."""
        pid = U(dr.maximum(PID, 0))
        g = lambda k: dr.gather(F, self.PTB, pid * PTS + k)
        o = mi.Point3f(g(0), g(1), g(2)); e1 = mi.Vector3f(g(3), g(4), g(5)); e2 = mi.Vector3f(g(6), g(7), g(8))
        n = mi.Vector3f(g(15), g(16), g(17))
        if mode == 'pt1':
            return P, n
        a = dr.dot(P - o, e1) / dr.squared_norm(e1); b = dr.dot(P - o, e2) / dr.squared_norm(e2)
        ia = dr.clamp(dr.floor(a * level), 0, level - 1); ib = dr.clamp(dr.floor(b * level), 0, level - 1)
        aa = (ia + u[0]) / level; bb = (ib + u[1]) / level
        return o + aa * e1 + bb * e2, n

    def _walk_probe(self, sampler, ray, st, on_contrib, active=None):
        """tracer_d01.Ctx._walk_from (R1 counting from the probe's first hit, complete estimator) + the lobe of the first interaction."""
        active = B_(True) if active is None else B_(active)
        scene = self.scene; ctx = mi.BSDFContext(); thr = mi.Spectrum(1.0)
        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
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
            if depth == 0:
                st['lobe'] = dr.select((bs.wo.z * si.wi.z) > 0, U(0), U(1))
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw; active &= dr.any(dr.neq(bw, 0.0))
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, st['ev1'], st['dmed'], st['prev_si'], st['prev_pdf'], st['prev_delta'], st['first'],
                        st['prev_obj_delta'], st['lobe'])
            dr.eval()
            if not dr.any(active):
                break

    # ------------------------------------------------------------------------------------------------ glass tables at (level, m)
    def build_glass_table(self, level, m, samples, seed, chunk_lanes=1 << 22):
        """R1 HIGH table of the dielectric object's outer-surface cells at grid level `level` (sphere (8l) x (4l); lens L72 x l) and
        m = k * k angular sub-bins per ECRO bin (bins of the cell's patch-centre frame): per (cell, bin, sub-bin) `samples` probes, a
        uniform point in the cell, a uniform direction in the sub-bin, outer side of the true normal only, mean over valid samples
        (build_table semantics). Returns T [ncell, 64 * m, 3] float32 (sub-bin index = bin * m + sz * k + sp) and cnt."""
        k = int(round(math.sqrt(m)))
        if self.obj_sphere:
            ncell = C.SPH_NPHI * C.SPH_NZ * level * level
        else:
            ncell = LB.n_patches(level)
        nslot = ncell * C.NB * m
        tot = nslot * samples; nch = max(1, -(-tot // chunk_lanes)); per = -(-samples // nch)
        acc = np.zeros((nslot, 4));
        for kk in range(nch):
            n = nslot * per
            sampler = Rng(seed * 7919 + 500 + kk, n)
            lane = dr.arange(U, n); slot = lane // per
            cell = slot // (C.NB * m); rem = slot % (C.NB * m); bn = rem // m; sb = rem % m
            u2 = sampler.next_2d()
            p, nn, fr = self._cell_point(cell, level, u2.x, u2.y)
            zb = F(bn // C.NPHI) * k + F(sb // k); pb = F(bn % C.NPHI) * k + F(sb % k)
            zz = (zb + sampler.next_1d()) / (C.NZ * k); ph = (pb + sampler.next_1d()) * (TWO_PI / (C.NPHI * k)) - math.pi
            r = dr.safe_sqrt(1.0 - zz * zz)
            t, bv, nf = fr
            w = t * (r * dr.cos(ph)) + bv * (r * dr.sin(ph)) + nf * zz
            ok = dr.dot(w, nn) > 1e-3
            ray = mi.Ray3f(p + w * 2e-3, -w)
            si = self.scene.ray_intersect(ray, ok)
            ok &= si.is_valid() & dr.eq(si.shape, self.obj) & (dr.norm(si.p - p) < 1e-3)
            buf = dr.zeros(F, nslot * 4); dr.eval(buf)
            st = self.init_state(n)

            def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                mm = mask & (st_['ev1'] >= 2)
                v = dr.select(mm, val, 0.0)
                scatter_add(buf, [(v[c], slot * 4 + c, mm) for c in range(3)])
            scatter_add(buf, [(F(1.0), slot * 4 + 3, ok)])
            self._walk_from(sampler, ray, mi.Spectrum(1.0), st, oc, active=ok)
            acc += np.array(buf, np.float64).reshape(nslot, 4)
            del buf, sampler, st
        cnt = np.maximum(acc[:, 3], 1)
        T = (acc[:, :3] / cnt[:, None]).reshape(ncell, C.NB * m, 3)
        return {'T': T.astype(np.float32), 'cnt': acc[:, 3].reshape(ncell, C.NB * m).astype(np.float32), 'level': level, 'm': m}

    def _cell_point(self, cell, level, a, b):
        """Uniform point, true normal and patch-centre frame of object cell `cell` at grid level `level`."""
        if self.obj_sphere:
            snp = C.SPH_NPHI * level; snz = C.SPH_NZ * level
            ip = F(cell % snp); iz = F(cell // snp)
            pz = mi.Point3f(0.0);
            zc = (iz + 0.5) * (2.0 / snz) - 1.0; phc = (ip + 0.5) * (TWO_PI / snp) - math.pi
            rc_ = dr.safe_sqrt(1.0 - zc * zc)
            n = mi.Vector3f(rc_ * dr.cos(phc), zc, rc_ * dr.sin(phc))
            yy = (iz + b) * (2.0 / snz) - 1.0; ph = (ip + a) * (TWO_PI / snp) - math.pi
            r = dr.safe_sqrt(1.0 - yy * yy)
            nn = mi.Vector3f(r * dr.cos(ph), yy, r * dr.sin(ph))
            p = self.SC + C.R_SPH * nn
        else:
            nr, ns, nrim, nb = LB.grid(level)
            ncap = nr * ns
            rim = cell >= 2 * ncap
            surf = dr.select(rim, U(2), cell // ncap)
            rcell = cell % ncap
            ir = F(rcell // ns); js = F(rcell % ns)
            rr = cell - 2 * ncap
            ib = F(rr // nrim); jr = F(rr % nrim)
            top = dr.eq(surf, 0); sg = dr.select(top, 1.0, -1.0); cc = dr.select(top, self.CTOP, self.CBOT)
            uc = (ir + 0.5) / nr; ctc = 1.0 - uc * (1.0 - LB.COS_TMAX); stc = dr.safe_sqrt(1.0 - ctc * ctc); phc = (js + 0.5) * (TWO_PI / ns) - math.pi
            ncap_c = mi.Vector3f(stc * dr.cos(phc), sg * ctc, stc * dr.sin(phc))
            phrc = (jr + 0.5) * (TWO_PI / nrim) - math.pi
            nrim_c = mi.Vector3f(dr.cos(phrc), 0.0, dr.sin(phrc))
            n = dr.select(rim, nrim_c, ncap_c)
            u = (ir + a) / nr; ct = 1.0 - u * (1.0 - LB.COS_TMAX); stt = dr.safe_sqrt(1.0 - ct * ct); ph = (js + b) * (TWO_PI / ns) - math.pi
            nc = mi.Vector3f(stt * dr.cos(ph), sg * ct, stt * dr.sin(ph))
            pcap = cc + LB.R_CURV * nc
            yr = ((ib + a) / nb - 0.5) * LB.EDGE; phr = (jr + b) * (TWO_PI / nrim) - math.pi
            nr_ = mi.Vector3f(dr.cos(phr), 0.0, dr.sin(phr))
            prim = self.LCv + mi.Vector3f(LB.R_AP * dr.cos(phr), yr, LB.R_AP * dr.sin(phr))
            p = dr.select(rim, prim, pcap); nn = dr.select(rim, nr_, nc)
        return p, nn, self._cell_frame(cell, level)


# ------------------------------------------------------------------------------------------------ isolated-object excursion samples
def chain_chunks(obj_cfg, level, samples, seed, chunk_lanes=1 << 22, root=None):
    """Stage C excursion samples of the isolated dielectric object (no room, no light): for every output cell (object cell at grid level
    `level`, ECRO bin d of its patch-centre frame) `samples` probes with the table / EXC semantics (uniform point in the cell, direction
    uniform in solid angle in the bin, valid if outer side of the true normal and the observer ray hits the point), and the complete
    delta chain sampled with the native BSDF (Fresnel choice, radiance mode) until the path leaves the object. Per valid sample:
      cell (output cell index = obj_cell * 64 + d), xe [3] (last object vertex), we [3] (outgoing ray direction, towards the light side),
      tau (throughput), flags (bit0 first lobe transmission, bit1 any internal reflection, bit2 any TIR, bit3 still inside after MAXD),
      nint (interactions in the chain)
    plus per output cell the valid count. Works for rough objects too (stochastic chain)."""
    cfg = {'object': dict(obj_cfg), 'lights': []}
    ctx_like = Ctx({'object': dict(obj_cfg), 'lights': []}, None, 32, root=root)
    if obj_cfg['shape'] == 'sphere':
        ncell = C.SPH_NPHI * C.SPH_NZ * level * level
    else:
        ncell = LB.n_patches(level)
    # an isolated scene with only the object
    d = {'type': 'scene'}
    if obj_cfg['shape'] == 'sphere':
        d['object'] = {'type': 'sphere', 'center': obj_cfg['c'], 'radius': C.R_SPH, 'bsdf': CB.material(obj_cfg['kind'])}
    else:
        ply = LB.ensure_ply(root or os.environ.get('D01B_LENS_DIR', str(HERE / '_lens_cache')), obj_cfg['c'])
        d['object'] = {'type': 'ply', 'filename': str(ply), 'bsdf': CB.material(obj_cfg['kind'])}
    scene = mi.load_dict(d)
    nslot = ncell * C.NB
    tot = nslot * samples; nch = max(1, -(-tot // chunk_lanes)); per = -(-samples // nch)
    ctx = mi.BSDFContext()

    def one(kk):              # one chunk; its Dr.Jit arrays are released on return
        n = nslot * per
        rng = Rng(seed * 7919 + kk, n)
        lane = dr.arange(U, n); slot = lane // per
        cell = slot // C.NB; bn = slot % C.NB
        u2 = rng.next_2d()
        p, nn, fr = ctx_like._cell_point(cell, level, u2.x, u2.y)
        wl = T0.Ctx.dir_in_bin(bn, rng.next_1d(), rng.next_1d())
        t, bv, nf = fr
        w = t * wl.x + bv * wl.y + nf * wl.z
        ok = dr.dot(w, nn) > 1e-3
        ray = mi.Ray3f(p + w * 2e-3, -w)
        si = scene.ray_intersect(ray, ok)
        ok &= si.is_valid() & (dr.norm(si.p - p) < 1e-3)
        active = B_(ok); thr = F(1.0); done = B_(False)
        xe = dr.zeros(mi.Point3f, n); we = dr.zeros(mi.Vector3f, n); tau = F(0.0)
        f_first = B_(False); f_ir = B_(False); f_tir = B_(False); nint = U(0)
        for depth in range(MAXD):
            bsdf = si.bsdf(ray)
            bs, bw = bsdf.sample(ctx, si, rng.next_1d(), rng.next_2d(), active)
            refl = (bs.wo.z * si.wi.z) > 0
            if depth == 0:
                f_first = active & ~refl
            inside = si.wi.z < 0
            f_ir = f_ir | (active & inside & refl)
            f_tir = f_tir | (active & inside & refl & mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta) & (bs.pdf > 0.999999))
            nint = dr.select(active, nint + 1, nint)
            thr = thr * bw[0]
            active &= dr.neq(bw[0], 0.0)
            ray = si.spawn_ray(si.to_world(bs.wo))
            si_n = scene.ray_intersect(ray, active)
            outm = active & ~si_n.is_valid()
            xe = dr.select(outm, si.p, xe); we = dr.select(outm, ray.d, we); tau = dr.select(outm, thr, tau); done |= outm
            active &= si_n.is_valid()
            si = si_n
            rng.schedule_state(); dr.schedule(si, ray, thr, active, xe, we, tau, done, f_first, f_ir, f_tir, nint); dr.eval()
            if not dr.any(active):
                break
        dr.eval(ok, done, xe, we, tau, active); dr.sync_thread()
        okh = np.asarray(ok, bool); dn = np.asarray(done, bool); act = np.asarray(active, bool)
        sl = np.repeat(np.arange(nslot, dtype=np.int64), per)
        keep = np.nonzero(okh)[0]
        fl = (np.asarray(f_first, bool)[keep].astype(np.uint8) | (np.asarray(f_ir, bool)[keep].astype(np.uint8) << 1)
              | (np.asarray(f_tir, bool)[keep].astype(np.uint8) << 2) | (act[keep].astype(np.uint8) << 3))
        return {'cnt': np.bincount(sl, weights=okh.astype(np.float64), minlength=nslot),
                'cell': sl[keep].astype(np.int64),
                'xe': np.stack([np.asarray(xe.x)[keep], np.asarray(xe.y)[keep], np.asarray(xe.z)[keep]], 1).astype(np.float64),
                'we': np.stack([np.asarray(we.x)[keep], np.asarray(we.y)[keep], np.asarray(we.z)[keep]], 1).astype(np.float64),
                'tau': np.where(dn[keep], np.asarray(tau)[keep], 0.0).astype(np.float64), 'flags': fl,
                'nint': np.asarray(nint)[keep].astype(np.uint8), 'ncell': ncell, 'nslot': nslot, 'per': per, 'nch': nch}

    for kk in range(nch):
        out = one(kk)
        dr.flush_malloc_cache()   # hand the chunk's freed Dr.Jit memory back to the driver before the consumer's (torch) work
        yield out


def chain_set(obj_cfg, level, samples, seed, chunk_lanes=1 << 22, root=None):
    """All chunks of chain_chunks concatenated (small sample counts only: rough / development)."""
    out = {k: [] for k in ('cell', 'xe', 'we', 'tau', 'flags', 'nint')}; cnt = None; meta = None
    for ch in chain_chunks(obj_cfg, level, samples, seed, chunk_lanes, root):
        for k in out:
            out[k].append(ch[k])
        cnt = ch['cnt'] if cnt is None else cnt + ch['cnt']; meta = ch
    res = {k: np.concatenate(v) for k, v in out.items()}
    res['cnt'] = cnt.astype(np.float32); res['ncell'] = meta['ncell']; res['level'] = level; res['samples'] = meta['per'] * meta['nch']
    return res


# ------------------------------------------------------------------------------------------------ light tracing onto a floor window
def floor_photons(cfg, n_photons, seed, centre, half=0.5, cell=0.005, chunk=1 << 23, root=None):
    """Floor irradiance [W/m^2-like units of the radiance scale] on a (2 half / cell)^2 grid centred at `centre` (x, z), by light tracing
    from the (single) spherical area light of cfg: uniform points on the light sphere, cosine directions about its outward normal,
    photon flux = L * pi * area / n. Photons are followed through delta dielectric interactions (Fresnel sampled, importance mode) and
    deposited at their first floor hit; split into 'direct' (no object interaction) and 'object' (>= 1 interaction with the dielectric
    object, delta interactions only). Paths hitting any other surface or a non-delta interaction are dropped (they are not first-event
    floor irradiance). Returns dict direct / object [ng, ng] float64 and the grid description."""
    sc = mi.load_dict(scene_dict(cfg, None, 32, 1, 0, None, root=root))
    ptr = {s.id(): s for s in sc.shapes()}
    floor = mi.ShapePtr(ptr['floor']); obj = mi.ShapePtr(ptr['object']) if 'object' in ptr else None
    l = cfg['lights'][0]; Lr = float(l['L'][0]); lc = np.array(l['pos'], float)
    area = 4 * math.pi * C.R_LIGHT ** 2
    ng = int(round(2 * half / cell))
    acc = {'direct': np.zeros(ng * ng), 'object': np.zeros(ng * ng)}
    ctx = mi.BSDFContext(mi.TransportMode.Importance)
    done = 0; k = 0
    while done < n_photons:
        n = min(chunk, n_photons - done)
        rng = Rng(seed * 7919 + k, n)
        u = rng.next_2d()
        z = 1 - 2 * u.x; phi = TWO_PI * u.y; r = dr.safe_sqrt(1 - z * z)
        nrm = mi.Vector3f(r * dr.cos(phi), z, r * dr.sin(phi))
        o = mi.Point3f(*[float(v) for v in lc]) + C.R_LIGHT * nrm
        dl = mi.warp.square_to_cosine_hemisphere(rng.next_2d())
        d = mi.Frame3f(nrm).to_world(dl)
        ray = mi.Ray3f(o + nrm * 1e-4, d)
        active = B_(True); thr = F(1.0); touched = B_(False)
        fx = F(0.0); fz = F(0.0); hitf = B_(False)
        for depth in range(MAXD):
            si = sc.ray_intersect(ray, active)
            is_floor = active & si.is_valid() & dr.eq(si.shape, floor)
            hitf |= is_floor; fx = dr.select(is_floor, si.p.x, fx); fz = dr.select(is_floor, si.p.z, fz)
            on_o = active & si.is_valid() & (dr.eq(si.shape, obj) if obj is not None else B_(False))
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            active = on_o & is_delta
            bs, bw = bsdf.sample(ctx, si, rng.next_1d(), rng.next_2d(), active)
            thr = dr.select(active, thr * bw[0], thr); touched |= active
            active &= dr.neq(bw[0], 0.0)
            ray = si.spawn_ray(si.to_world(bs.wo))
            rng.schedule_state(); dr.schedule(ray, thr, active, touched, hitf, fx, fz); dr.eval()
            if not dr.any(active):
                break
        dr.eval(hitf, fx, fz, thr, touched); dr.sync_thread()
        hf = np.asarray(hitf, bool); X = np.asarray(fx); Z = np.asarray(fz); th = np.asarray(thr, np.float64); tc = np.asarray(touched, bool)
        ix = np.floor((X - (centre[0] - half)) / cell).astype(np.int64); iz = np.floor((Z - (centre[1] - half)) / cell).astype(np.int64)
        inw = hf & (ix >= 0) & (ix < ng) & (iz >= 0) & (iz < ng)
        flux = Lr * math.pi * area / n_photons
        for key, msk in (('direct', inw & ~tc), ('object', inw & tc)):
            acc[key] += np.bincount((iz * ng + ix)[msk], weights=th[msk] * flux, minlength=ng * ng)
        done += n; k += 1
        del rng, ray
    return {key: v.reshape(ng, ng) / (cell * cell) for key, v in acc.items()} | {'grid': {'centre_xz': list(centre), 'half': half, 'cell': cell, 'ng': ng}}
