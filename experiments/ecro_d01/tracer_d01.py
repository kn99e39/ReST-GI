"""D01 experiment-local physical tracer (Mitsuba 3.5.1 cuda_ad_rgb ray intersection and native BSDFs; nothing shared is modified).

Estimators
  Q  (corrected offline estimator) camera / probe path tracing equivalent to Mitsuba 'path': next-event estimation (NEE) at every
     non-delta vertex, BSDF sampling with emitter hits, MIS (balance heuristic) between the two; emitter hits after a delta vertex
     carry weight 1 (the only way a camera path reaches the light-side-delta family). Max depth 64, no Russian roulette.
     Every contribution is attached to the vertex that precedes the light and tagged by
       family   REACH (that vertex is non-delta)  /  UNREACH (it is delta: caustics, light transmitted through smooth glass)
       events   under R0 (every interaction is one event; the current ECRO counting), R1 (a run of consecutive DELTA interactions on
                the dielectric object is one event; XDT / WL100 excursion precedent) and R1x (diagnostic only: a run of consecutive
                interactions of ANY lobe on the dielectric object is one event)
       EMITVIS  the camera sees the emitter directly or through delta vertices only (emitter visibility, not GI)
       Bcov     the contribution is produced by the ORIGINAL ECRO estimator rules (pt86: NEE only, every vertex front-facing with the
                incident and the sampled / NEE direction on the front side, no emission at hits); only REACH can be Bcov
       dmed     the path has had at least one interaction with the dielectric object (dielectric-mediated transport)
       address  for HIGH contributions (events >= 3) the class of the rule's event-2 vertex: 1 non-dielectric surface,
                2 dielectric outer surface hit from outside (front hemisphere address), 3 dielectric hit from inside (back face)
  B  (original ECRO estimator rules, emulated on the D01 fixtures): render_b(): NEE-only with weight 1, opaque shadow rays, paths end
     at back faces and at transmissions, no emission at hits.

ECRO interface (pt86 semantics on the D01 layout): source(): NEE direct irradiance by incident bin per patch; state_rays(): hit patch /
outgoing bin per state ray (back faces -1); build_table(): physical probe tables under R1 with Q (complete: REACH + UNREACH);
camera(): Q decomposition + optional table readouts at the R1 event-2 vertex (throughput * T[cell(x2), bin(x2 -> x1)]).
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import mitsuba as mi  # noqa: E402
mi.set_variant(os.environ.get('D01_VARIANT', 'cuda_ad_rgb'))
import drjit as dr  # noqa: E402
# Local RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6 (D01 dev check 2026-12-04): with recorded loops the cuda film accumulation of mi.render is
# wrong (pixels fully covered by a 200-radiance emitter read 55-600 at 1024 spp per pass, 89-360 at 256; exact at <= 16) and the image
# carries a +5-8 % one-bounce excess against Mitsuba's own path integrator called on the same rays with host accumulation; with loop
# recording disabled the film is exact at every spp. Our own walks use Python loops (unaffected). On LabServer69 (RTX 3090, same versions;
# the WL119A execution machine) the film is exact with recorded loops and path / ptracer agree (dev check 2026-12-04), so recorded loops
# stay on by default there; D01_LOOP_RECORD=0 disables them (required on the local RTX 5080).
dr.set_flag(dr.JitFlag.LoopRecord, os.environ.get('D01_LOOP_RECORD', '1') == '1')

F, U, I32, B_ = mi.Float, mi.UInt32, mi.Int32, mi.Bool
MAXD = 64
TWO_PI = 2 * math.pi
NBUCK = 35
# bucket layout of camera(): 0 total, 1 EMITVIS, 2 + r*6 + fam*3 + (ev-1) for r in (R0, R1, R1x), 20 + (ev-1) Bcov (R0 events),
# 23 + (ev-1) dielectric-mediated (R1 events), 26 + r*3 + (class-1) HIGH mass by event-2 address class
B_TOTAL, B_EMITVIS, B_BCOV, B_DMED, B_ADDR = 0, 1, 20, 23, 26


def s32(x):
    return int(x) % 4294967291


class Rng:
    """Per-lane PCG32 with an opaque seed (no kernel recompile per launch) and TEA-hashed per-lane state / sequence (decorrelated
    lanes, as Mitsuba's independent sampler; the WL112 initseq = lane-index correlation is avoided)."""

    def __init__(self, seed, n):
        v0, v1 = mi.sample_tea_32(dr.opaque(U, s32(seed)), dr.arange(U, n))
        self.r = mi.PCG32(size=n, initstate=mi.UInt64(v0) | (mi.UInt64(v1) << 32), initseq=mi.UInt64(v1))

    def next_1d(self):
        return self.r.next_float32()

    def next_2d(self):
        return mi.Point2f(self.r.next_float32(), self.r.next_float32())

    def schedule_state(self):
        dr.schedule(self.r.state, self.r.inc)


def scatter_add(buf, items):
    """Accumulate (value, index, mask) triples into buf. Dr.Jit 0.4.6 applies a scatter_reduce that is queued inside the multi-kernel
    path loop twice or with stale inputs (D01 dev check 2026-12-04, 32 x 32, 1 spp, against a host-side tally of the same lanes: lazy
    2.0x; inputs evaluated but not flushed: 932 / 1024 pixels wrong; inputs evaluated + immediate flush: equal to 3e-8). Hence: evaluate
    every input, scatter, flush at once."""
    items = [(v, i, B_(m) if isinstance(m, bool) else m) for v, i, m in items]
    dr.eval(*[x for it in items for x in it])
    for v, i, m in items:
        dr.scatter_reduce(dr.ReduceOp.Add, buf, v, i, m)
    dr.eval()


def bucket_rule(r, fam, ev):
    return 2 + r * 6 + fam * 3 + ev


def material(kind):
    if kind == 'diel':
        return {'type': 'dielectric', 'int_ior': 1.5, 'ext_ior': 1.0}
    if kind == 'match':
        return {'type': 'dielectric', 'int_ior': 1.0, 'ext_ior': 1.0}
    if kind == 'rough':
        return {'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': 0.1, 'int_ior': 1.5, 'ext_ior': 1.0}
    if kind == 'opaque':
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': list(C.ALBEDO[4])}}
    raise ValueError(kind)


def sensor_dict(cam, res, spp, seed=0):
    c = C.CAMERAS[cam]
    return {'type': 'perspective', 'fov': c['fov'], 'to_world': mi.ScalarTransform4f.look_at(origin=c['o'], target=c['t'], up=[0, 1, 0]),
            'sampler': {'type': 'independent', 'sample_count': spp, 'seed': seed},
            'film': {'type': 'hdrfilm', 'width': res, 'height': res, 'rfilter': {'type': 'box'}, 'pixel_format': 'rgb'}}


def scene_dict(cfg, cam='V0', res=256, spp=64, seed=0, integrator='path'):
    T = mi.ScalarTransform4f
    d = {'type': 'scene'}
    if integrator:
        d['integrator'] = {'type': integrator, 'max_depth': MAXD, 'rr_depth': MAXD}
    if cam:
        d['sensor'] = sensor_dict(cam, res, spp, seed)
    for (name, c, u, v, hu, hv, nu, nv, m) in C.rects():
        n = np.cross(u, v)
        M = np.eye(4); M[:3, 0] = u * hu; M[:3, 1] = v * hv; M[:3, 2] = n; M[:3, 3] = c
        d[name] = {'type': 'rectangle', 'to_world': T(M.tolist()), 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': list(C.ALBEDO[m])}}}
    o = cfg['object']
    if o['shape'] == 'sphere':
        d['object'] = {'type': 'sphere', 'center': o['c'], 'radius': C.R_SPH, 'bsdf': material(o['kind'])}
    elif o['shape'] == 'slab':
        d['object'] = {'type': 'cube', 'to_world': T().translate(o['c']).rotate([0, 1, 0], math.degrees(o['yaw'])).scale(list(C.SLAB_HALF)),
                       'bsdf': material(o['kind'])}
    for k, l in enumerate(cfg['lights']):
        d[f'light{k}'] = {'type': 'sphere', 'center': l['pos'], 'radius': C.R_LIGHT,
                          'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': l['L']}},
                          'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0.0}}}   # black: paths end at the light
    return d


def reference(cfg, cam, res, spp, seed, integrator, chunk=1024):
    """Native Mitsuba render (independent physical reference P); passes of <= chunk spp with independent seeds; float64 mean."""
    sc = mi.load_dict(scene_dict(cfg, cam, res, min(spp, chunk), seed, integrator))
    acc = np.zeros((res, res, 3), np.float64); n = 0
    for k in range(-(-spp // chunk)):
        s = min(chunk, spp - k * chunk)
        acc += s * np.array(mi.render(sc, spp=s, seed=s32(seed * 100003 + k)), np.float64); n += s
    return (acc / n).astype(np.float32)


class Ctx:
    """Scene + layout + Dr.Jit handles of one configuration."""

    def __init__(self, cfg, cam='V0', res=256):
        self.cfg = cfg; self.cam = cam; self.res = res
        self.scene = mi.load_dict(scene_dict(cfg, cam, res, 1, 0, None))
        self.L = C.Layout(cfg)
        ptr = {s.id(): s for s in self.scene.shapes()}
        self.rect_ptrs = [mi.ShapePtr(ptr[r[0]]) for r in C.rects()]
        self.has_obj = 'object' in ptr
        self.obj = mi.ShapePtr(ptr['object'] if self.has_obj else ptr['floor'])     # dummy pointer without an object (masked below)
        self.obj_diel = self.has_obj and cfg['object']['kind'] in ('diel', 'rough', 'match')
        self.obj_sphere = cfg['object']['shape'] == 'sphere'
        self.PTB = F(self.L.ptb().ravel())
        self.RT = F(self.L.rect_table().ravel())
        self.CB = U(self.L.CBASE.astype(np.uint32)); self.CL = U(self.L.CLEV.astype(np.uint32))
        self.ALB = F(np.array([C.ALBEDO.get(m, (0, 0, 0)) for m in range(C.NMAT)], np.float32).ravel())
        self.SC = mi.Point3f(*[float(v) for v in self.L.SC])
        self.sensor = self.scene.sensors()[0] if self.scene.sensors() else None

    # ------------------------------------------------------------------------------------------------ patch lookup
    def rect_index(self, si):
        ri = I32(-1)
        for k, p in enumerate(self.rect_ptrs):
            ri = dr.select(dr.eq(si.shape, p), I32(k), ri)
        return ri

    def frame(self, pid):
        g = lambda k: dr.gather(F, self.PTB, U(pid) * 21 + k)
        return mi.Vector3f(g(9), g(10), g(11)), mi.Vector3f(g(12), g(13), g(14)), mi.Vector3f(g(15), g(16), g(17))

    @staticmethod
    def bin_of(x, y, z):
        iz = dr.clamp(dr.floor(z * C.NZ), 0, C.NZ - 1)
        ip = dr.clamp(dr.floor((dr.atan2(y, x) + math.pi) * (C.NPHI / TWO_PI)), 0, C.NPHI - 1)
        return U(iz) * C.NPHI + U(ip)

    def locate(self, si, w, sub=1):
        """(patch id or -1, bin of the world direction w in the patch frame, sub-cell index in a sub x sub grid of the patch)."""
        ri = self.rect_index(si)
        rr = U(dr.maximum(ri, 0))
        gr = lambda k: dr.gather(F, self.RT, rr * 14 + k)
        rel = si.p - mi.Point3f(gr(0), gr(1), gr(2))
        a = (dr.dot(rel, mi.Vector3f(gr(3), gr(4), gr(5))) / gr(9) + 1.0) * 0.5 * gr(11)
        b = (dr.dot(rel, mi.Vector3f(gr(6), gr(7), gr(8))) / gr(10) + 1.0) * 0.5 * gr(12)
        iu = dr.clamp(dr.floor(a), 0, gr(11) - 1); iv = dr.clamp(dr.floor(b), 0, gr(12) - 1)
        ci = U(gr(13) + iu + gr(11) * iv)
        cb = dr.gather(U, self.CB, ci); lev = F(dr.gather(U, self.CL, ci))     # coarse cell -> first patch id, refinement level
        fa = (a - iu) * lev; fb = (b - iv) * lev
        ku = dr.clamp(dr.floor(fa), 0, lev - 1); kv = dr.clamp(dr.floor(fb), 0, lev - 1)
        pid_r = I32(cb) + I32(ku + lev * kv)
        su_r = dr.clamp(dr.floor((fa - ku) * sub), 0, sub - 1); sv_r = dr.clamp(dr.floor((fb - kv) * sub), 0, sub - 1)
        q = (si.p - self.SC) * (1.0 / C.R_SPH)
        snp, snz = self.L.SNPHI, self.L.SNZ
        zz = (q.y + 1.0) * 0.5 * snz
        pp = (dr.atan2(q.z, q.x) + math.pi) * (snp / TWO_PI)
        iz = dr.clamp(dr.floor(zz), 0, snz - 1); ip = dr.clamp(dr.floor(pp), 0, snp - 1)
        pid_s = I32(self.L.NRECT + ip + snp * iz)
        su_s = dr.clamp(dr.floor((pp - ip) * sub), 0, sub - 1); sv_s = dr.clamp(dr.floor((zz - iz) * sub), 0, sub - 1)
        on_sph = dr.eq(si.shape, self.obj) & self.obj_sphere
        pid = dr.select(ri >= 0, pid_r, dr.select(on_sph, pid_s, I32(-1)))
        su = dr.select(ri >= 0, su_r, su_s); sv = dr.select(ri >= 0, sv_r, sv_s)
        t, bv, n = self.frame(U(dr.maximum(pid, 0)))
        return pid, self.bin_of(dr.dot(w, t), dr.dot(w, bv), dr.dot(w, n)), U(su) + U(sv) * sub

    def patch_point(self, pid, a, b):
        """Uniform-area point on patch pid from (a, b) in [0, 1)^2 and its geometric normal."""
        g = lambda k: dr.gather(F, self.PTB, U(pid) * 21 + k)
        pr = mi.Point3f(g(0), g(1), g(2)) + a * mi.Vector3f(g(3), g(4), g(5)) + b * mi.Vector3f(g(6), g(7), g(8))
        yy = (g(20) + b) * (2.0 / self.L.SNZ) - 1.0
        ph = (g(19) + a) * (TWO_PI / self.L.SNPHI) - math.pi
        r = dr.safe_sqrt(1.0 - yy * yy)
        ns = mi.Vector3f(r * dr.cos(ph), yy, r * dr.sin(ph))
        sph = g(18) > 0.5
        t, bv, n = self.frame(pid)
        return dr.select(sph, self.SC + C.R_SPH * ns, pr), dr.select(sph, ns, n)

    @staticmethod
    def dir_in_bin(bn, a, b):
        z = (F(bn // C.NPHI) + a) * (1.0 / C.NZ)
        phi = (F(bn % C.NPHI) + b) * (TWO_PI / C.NPHI) - math.pi
        r = dr.safe_sqrt(1.0 - z * z)
        return mi.Vector3f(r * dr.cos(phi), r * dr.sin(phi), z)

    @staticmethod
    def init_state(n, ev_start=0, first=True, prev_delta=True):
        z = U(0) if ev_start == 0 else U(ev_start)
        return {'ev0': U(z), 'ev1': U(z), 'ev1x': U(z), 'a0': U(0), 'a1': U(0), 'a1x': U(0), 'dmed': B_(False), 'bcov': B_(True),
                'prev_si': dr.zeros(mi.SurfaceInteraction3f), 'prev_pdf': F(1.0), 'prev_delta': B_(prev_delta), 'first': B_(first),
                'prev_obj_delta': B_(False), 'prev_obj': B_(False), 'all_delta': B_(True)}

    # ------------------------------------------------------------------------------------------------ camera decomposition + readout
    def camera(self, spp, seed, tables=None, chunk=32):
        """Per-pixel mean contributions [res, res, NBUCK, 3] (float64) and, with tables, readouts [res, res, n_tables, 2, 3] split by
        the class of the R1 event-2 vertex x2 (0 non-dielectric surface, 1 dielectric outer surface) + per-table address-miss fraction.
        tables: list of dicts {'T': array [ncell * NB * 3] (cell = pid * sub^2 + subcell), 'sub': s}."""
        res = self.res; n_pix = res * res
        acc = np.zeros((n_pix * NBUCK, 3), np.float64)
        nt = len(tables) if tables else 0
        acc_r = np.zeros((n_pix * max(nt, 1) * 2, 3), np.float64); miss = np.zeros(max(nt, 1))
        Tf = [F(np.ascontiguousarray(t['T'], np.float32).ravel()) for t in tables] if tables else []
        done = 0; launch = 0
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            sampler = Rng(seed * 1000003 + launch, n)
            idx = dr.arange(U, n); pix = idx // b
            px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
            ray, _ = self.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
            buf = dr.zeros(F, n_pix * NBUCK * 3)
            bufr = dr.zeros(F, n_pix * max(nt, 1) * 2 * 3); bufm = dr.zeros(F, max(nt, 1))
            dr.eval(buf, bufr, bufm)   # evaluated before any scatter (Dr.Jit 0.4.6 lazy-scatter double count)

            def on_contrib(val, fam_un, st, mask, emitter_hit, bcov_extra=None):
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
                fam = U(dr.select(fam_un, 1, 0))
                evs = [dr.minimum(dr.maximum(st[k], 1), 3) - 1 for k in ('ev0', 'ev1', 'ev1x')]
                for r in range(3):
                    put(U(2 + r * 6) + fam * 3 + evs[r], val, m)
                bc = st['bcov'] & ~fam_un & m
                if bcov_extra is not None:
                    bc &= bcov_extra
                put(U(B_BCOV) + evs[0], val, bc)
                put(U(B_DMED) + evs[1], val, m & st['dmed'])
                for r, ak in enumerate(('a0', 'a1', 'a1x')):
                    hm = m & dr.eq(evs[r], 2) & (st[ak] > 0)
                    put(U(B_ADDR + r * 3) + dr.maximum(st[ak], 1) - 1, val, hm)
                scatter_add(buf, items)

            def on_vertex(si, ray_, st, newev, mask):
                if not nt:
                    return None
                at2 = newev & dr.eq(st['ev1'], 2)
                for k, (t, T) in enumerate(zip(tables, Tf)):
                    pid, bn, sc = self.locate(si, -ray_.d, t['sub'])
                    ok = at2 & (pid >= 0)
                    bad = at2 & ((pid < 0) | dr.eq(st['a1'], 3))
                    ok &= ~bad
                    cell = (U(dr.maximum(pid, 0)) * (t['sub'] * t['sub']) + sc) * C.NB + bn
                    slot = (pix * nt + k) * 2 + dr.select(dr.eq(st['a1'], 2), U(1), U(0))
                    scatter_add(bufr, [(st['thr'][c] * dr.gather(F, T, cell * 3 + c, ok), slot * 3 + c, ok) for c in range(3)])
                    scatter_add(bufm, [(F(1.0), U(k), bad)])
                return None

            st = self.init_state(n)
            self._walk_with_thr(sampler, ray, st, on_contrib, on_vertex if nt else None)
            acc += np.array(buf, np.float64).reshape(-1, 3)
            if nt:
                acc_r += np.array(bufr, np.float64).reshape(-1, 3); miss += np.array(bufm, np.float64)
            done += b; launch += 1
            del buf, bufr, sampler
        out = (acc / spp).reshape(res, res, NBUCK, 3)
        if nt:
            return out, (acc_r / spp).reshape(res, res, nt, 2, 3), miss / (spp * n_pix)
        return out

    def _walk_with_thr(self, sampler, ray, st, on_contrib, on_vertex):
        """walk() that exposes the current throughput to on_vertex through st['thr'] (the throughput BEFORE the vertex's BSDF)."""
        scene = self.scene; ctx = mi.BSDFContext(); active = B_(True); thr = mi.Spectrum(1.0)
        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
            em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
            ds = mi.DirectionSample3f(scene, si, st['prev_si'])
            pdf_l = scene.pdf_emitter_direction(st['prev_si'], ds, ~st['prev_delta'] & ~st['first'])
            w_b = dr.select(st['prev_delta'] | st['first'], 1.0, st['prev_pdf'] / dr.maximum(st['prev_pdf'] + pdf_l, 1e-30))
            on_contrib(thr * em.eval(si, hit_em) * w_b, st['prev_delta'], st, hit_em, True)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            on_obj = dr.eq(si.shape, self.obj) & self.obj_diel
            front = si.wi.z > 1e-6
            merge1 = is_delta & on_obj & st['prev_obj_delta']
            mergex = on_obj & st['prev_obj']
            st['ev0'] = dr.select(active, st['ev0'] + 1, st['ev0'])
            st['ev1'] = dr.select(active & ~merge1, st['ev1'] + 1, st['ev1'])
            st['ev1x'] = dr.select(active & ~mergex, st['ev1x'] + 1, st['ev1x'])
            cls = dr.select(~on_obj, U(1), dr.select(front, U(2), U(3)))
            for key, evk, newv in (('a0', 'ev0', active), ('a1', 'ev1', active & ~merge1), ('a1x', 'ev1x', active & ~mergex)):
                st[key] = dr.select(newv & dr.eq(st[evk], 2), cls, st[key])
            st['dmed'] = st['dmed'] | (active & on_obj)
            if on_vertex is not None:
                st['thr'] = thr
                on_vertex(si, ray, st, active & ~merge1, active)
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            wo_l = si.to_local(dsn.d)
            fv, pdf_b = bsdf.eval_pdf(ctx, si, wo_l, act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            nee_front = front & (wo_l.z > 1e-6)
            on_contrib(thr * fv * emw * w_l, B_(False), st, act_nee & (dsn.pdf > 0), False, nee_front)
            bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0))
            st['bcov'] = st['bcov'] & front & (bs.wo.z > 1e-6)
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj; st['prev_obj'] = on_obj
            st['all_delta'] = st['all_delta'] & sd
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, st['ev0'], st['ev1'], st['ev1x'], st['a0'], st['a1'], st['a1x'], st['dmed'], st['bcov'],
                        st['prev_si'], st['prev_pdf'], st['prev_delta'], st['prev_obj_delta'], st['prev_obj'], st['all_delta'])
            dr.eval()
            if not dr.any(active):
                break

    # ------------------------------------------------------------------------------------------------ original ECRO estimator rules
    def render_b(self, spp, seed, chunk=64, depth=MAXD):
        """Arm B: pt86 rules on the D01 fixture. NEE (weight 1) at non-delta vertices hit from the front with the light on the front side;
        opaque shadow rays; BSDF sampling continues only on the front side (a transmission ends the path, as does a back-face hit);
        no emission at hits. Returns [res, res, 4, 3]: events 1, 2, 3+ (R0) and total."""
        res = self.res; n_pix = res * res; scene = self.scene; ctx = mi.BSDFContext()
        acc = np.zeros((n_pix * 4, 3), np.float64); done = 0; launch = 0
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            sampler = Rng(seed * 1000003 + launch, n)
            idx = dr.arange(U, n); pix = idx // b
            px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
            ray, _ = self.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
            buf = dr.zeros(F, n_pix * 4 * 3); dr.eval(buf); thr = mi.Spectrum(1.0); active = B_(True)
            for k in range(1, depth + 1):
                si = scene.ray_intersect(ray, active)
                em = si.emitter(scene, active)
                active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
                bsdf = si.bsdf(ray)
                is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
                act = active & ~is_delta
                dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
                wo = si.to_local(dsn.d)
                act &= wo.z > 1e-6
                fv = bsdf.eval(ctx, si, wo, act)
                v = dr.select(act & (dsn.pdf > 0), thr * fv * emw, 0.0)
                e = min(k, 3) - 1
                scatter_add(buf, [(v[c], (pix * 4 + e) * 3 + c, act) for c in range(3)] + [(v[c], (pix * 4 + 3) * 3 + c, act) for c in range(3)])
                bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
                thr = thr * bw
                active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
                ray = si.spawn_ray(si.to_world(bs.wo))
                sampler.schedule_state(); dr.schedule(ray, thr, active); dr.eval()
                if not dr.any(active):
                    break
            acc += np.array(buf, np.float64).reshape(-1, 3); done += b; launch += 1
        return (acc / spp).reshape(res, res, 4, 3)

    # ------------------------------------------------------------------------------------------------ ECRO source field / state rays
    def source(self, lights_cfg, light_samples=64, seed=1):
        """s [N, NB, 3]: patch-averaged direct irradiance by incident-direction bin (NEE, opaque shadow rays; area light sampled).
        Source points: PSRC fixed seeded uniform points per patch (ECRO86 PSRC; ECRO86 reused one point set for every patch and
        point lights, D01 draws per patch), light_samples NEE samples of the area light per point."""
        L = self.L; N = L.N
        rs = np.random.default_rng(1301)
        up = rs.random((2, N, C.PSRC)).astype(np.float32)
        lane_p = np.repeat(np.arange(N * C.PSRC), light_samples)
        pid = U((lane_p // C.PSRC).astype(np.uint32))
        a = F(up[0].ravel()[lane_p]); b = F(up[1].ravel()[lane_p])
        p, nn = self.patch_point(pid, a, b)
        t, bv, n = self.frame(pid)
        si = dr.zeros(mi.SurfaceInteraction3f, len(lane_p))
        si.p = p; si.n = nn; si.sh_frame = mi.Frame3f(nn); si.wi = mi.Vector3f(0, 0, 1)
        sampler = Rng(seed, len(lane_p))
        dsn, emw = self.scene.sample_emitter_direction(si, sampler.next_2d(), True, B_(True))
        cs = dr.dot(dsn.d, nn)
        ok = (cs > 1e-6) & (dsn.pdf > 0)
        e = dr.select(ok, emw * cs, 0.0)
        bn = self.bin_of(dr.dot(dsn.d, t), dr.dot(dsn.d, bv), dr.dot(dsn.d, n))
        slot = pid * C.NB + bn
        dr.eval(e, slot); dr.sync_thread()
        sl = np.asarray(slot); s = np.zeros((N * C.NB, 3))
        for c in range(3):
            s[:, c] = np.bincount(sl, weights=np.asarray(e[c], np.float64), minlength=N * C.NB)
        return (s / (C.PSRC * light_samples)).reshape(N, C.NB, 3).astype(np.float32)

    def state_rays(self, seed=86001):
        """hit [N, K] (patch id, -1 none / back face), dbin [N, K] (outgoing bin at the hit patch), cz [N, K] (patch-frame cosine of the
        ray, for the E1 quadrature weight cz * DOMEGA_BIN / KAPPA); fixed seeded points / directions (independent per patch)."""
        L = self.L; N = L.N
        rs = np.random.default_rng(seed)
        us = rs.random((4, N * C.K)).astype(np.float32)
        ri = dr.arange(U, N * C.K); pid = ri // C.K; k = ri % C.K
        p, nn = self.patch_point(pid, F(us[0]), F(us[1]))
        t, bv, n = self.frame(pid)
        wl = self.dir_in_bin(k // C.KAPPA, F(us[2]), F(us[3]))
        w = t * wl.x + bv * wl.y + n * wl.z
        ok = dr.dot(w, nn) > 1e-3
        si = self.scene.ray_intersect(mi.Ray3f(p + nn * 1e-4, w), ok)
        valid = ok & si.is_valid() & dr.eq(si.emitter(self.scene, ok), None)
        front = dr.dot(si.n, -w) > 1e-6
        ph, bh, _ = self.locate(si, -w)
        hit = dr.select(valid & front & (ph >= 0), ph, I32(-1))
        dr.eval(hit, bh); dr.sync_thread()
        return (np.asarray(hit).astype(np.int32).reshape(N, C.K), np.asarray(bh).astype(np.uint8).reshape(N, C.K),
                np.asarray(wl.z, np.float32).reshape(N, C.K))

    # ------------------------------------------------------------------------------------------------ physical probe tables (R1)
    def build_table(self, samples, seed, sub=1, glass_samples=None, chunk_lanes=1 << 22):
        """Physical HIGH table under R1 with the complete Q estimator: T[cell, NB, 3] with cell = pid * sub^2 + subcell, the bin-
        averaged outgoing radiance of probe events >= 2 (camera events >= 3), plus its dielectric-mediated part and the valid count.
        Lambert patches: isotropic estimator (cosine gather from uniform points of the cell; exact for Lambert), replicated over bins.
        Dielectric patches: per-bin probes (uniform point in the cell, uniform direction in the bin, outer side only; pt86 averages over
        valid samples). Returns dict T [ncell, NB, 3], D (dielectric-mediated part), F1 (dielectric cells only: the probe-event-1
        outgoing radiance = the excursion's direct response, used by the source-encoding diagnostic) and cnt [ncell, NB]."""
        L = self.L; N = L.N; s2 = sub * sub; ncell = N * s2
        diel = L.diel_patch
        out = np.zeros((ncell, C.NB, 3)); outd = np.zeros((ncell, C.NB, 3)); out1 = np.zeros((ncell, C.NB, 3)); cnt = np.zeros((ncell, C.NB))
        # ---- Lambert cells (isotropic)
        lam_cells = np.array([c for c in range(ncell) if not diel[c // s2]], np.int64)
        if len(lam_cells):
            tot = len(lam_cells) * samples; nch = max(1, -(-tot // chunk_lanes)); per = -(-samples // nch)
            accL = np.zeros((len(lam_cells), 2, 3))
            for k in range(nch):
                n = len(lam_cells) * per
                sampler = Rng(seed * 7919 + k, n)
                lane = dr.arange(U, n); ci = lane // per
                cell = dr.gather(U, U(lam_cells.astype(np.uint32)), ci)
                pid = cell // s2; sc = cell % s2
                u2 = sampler.next_2d()
                a = (F(sc % sub) + u2.x) / sub; b = (F(sc // sub) + u2.y) / sub
                p, nn = self.patch_point(pid, a, b)
                fr = mi.Frame3f(nn)
                wl = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
                w = fr.to_world(wl)
                si0 = dr.zeros(mi.SurfaceInteraction3f, n); si0.p = p; si0.n = nn
                alb = self._albedo_of_patch(pid)
                ray = mi.Ray3f(p + nn * 1e-4, w)
                buf = dr.zeros(F, len(lam_cells) * 2 * 3); dr.eval(buf)
                st = self.init_state(n, ev_start=1, first=False, prev_delta=True)
                st['prev_si'] = si0

                def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                    m = mask & (st_['ev1'] >= 2)
                    v = dr.select(m, val, 0.0)
                    scatter_add(buf, [(v[c], (ci * 2) * 3 + c, m) for c in range(3)] + [(v[c], (ci * 2 + 1) * 3 + c, m & st_['dmed']) for c in range(3)])
                self._walk_from(sampler, ray, mi.Spectrum(alb), st, oc)
                accL += np.array(buf, np.float64).reshape(len(lam_cells), 2, 3)
                del buf, sampler
            accL /= per * nch
            out[lam_cells] = accL[:, None, 0, :]; outd[lam_cells] = accL[:, None, 1, :]; cnt[lam_cells] = per * nch
        # ---- dielectric cells (per bin)
        d_cells = np.array([c for c in range(ncell) if diel[c // s2]], np.int64)
        if len(d_cells):
            gs = glass_samples or samples
            nslot = len(d_cells) * C.NB; tot = nslot * gs; nch = max(1, -(-tot // chunk_lanes)); per = -(-gs // nch)
            accD = np.zeros((nslot, 4, 3))
            for k in range(nch):
                n = nslot * per
                sampler = Rng(seed * 7919 + 500 + k, n)
                lane = dr.arange(U, n); slot = lane // per
                cell = dr.gather(U, U(d_cells.astype(np.uint32)), slot // C.NB); bn = slot % C.NB
                pid = cell // s2; sc = cell % s2
                u2 = sampler.next_2d()
                a = (F(sc % sub) + u2.x) / sub; b = (F(sc // sub) + u2.y) / sub
                p, nn = self.patch_point(pid, a, b)
                t, bv, nf = self.frame(pid)
                wl = self.dir_in_bin(bn, sampler.next_1d(), sampler.next_1d())
                w = t * wl.x + bv * wl.y + nf * wl.z
                ok = dr.dot(w, nn) > 1e-3
                ray = mi.Ray3f(p + w * 2e-3, -w)
                si = self.scene.ray_intersect(ray, ok)
                ok &= si.is_valid() & (dr.norm(si.p - p) < 1e-3)
                buf = dr.zeros(F, nslot * 4 * 3); dr.eval(buf)
                st = self.init_state(n)

                def oc(val, fam_un, st_, mask, emitter_hit, bcov_extra=None):
                    m = mask & (st_['ev1'] >= 2)
                    m1 = mask & dr.eq(st_['ev1'], 1)
                    v = dr.select(m, val, 0.0); v1 = dr.select(m1, val, 0.0)
                    scatter_add(buf, [(v[c], (slot * 4) * 3 + c, m) for c in range(3)] + [(v[c], (slot * 4 + 1) * 3 + c, m & st_['dmed']) for c in range(3)]
                                + [(v1[c], (slot * 4 + 3) * 3 + c, m1) for c in range(3)])
                scatter_add(buf, [(F(1.0), (slot * 4 + 2) * 3 + c, ok) for c in range(3)])
                self._walk_from(sampler, ray, mi.Spectrum(1.0), st, oc, active=ok)
                accD += np.array(buf, np.float64).reshape(nslot, 4, 3)
                del buf, sampler
            c_ = np.maximum(accD[:, 2, 0], 1)
            out[d_cells] = (accD[:, 0, :] / c_[:, None]).reshape(len(d_cells), C.NB, 3)
            outd[d_cells] = (accD[:, 1, :] / c_[:, None]).reshape(len(d_cells), C.NB, 3)
            out1[d_cells] = (accD[:, 3, :] / c_[:, None]).reshape(len(d_cells), C.NB, 3)
            cnt[d_cells] = accD[:, 2, 0].reshape(len(d_cells), C.NB)
        return {'T': out.astype(np.float32), 'D': outd.astype(np.float32), 'F1': out1.astype(np.float32), 'cnt': cnt.astype(np.float32), 'sub': sub}

    def _albedo_of_patch(self, pid):
        mats = U(self.L.PMAT.astype(np.uint32))
        m = dr.gather(U, mats, U(pid))
        return mi.Color3f(dr.gather(F, self.ALB, m * 3), dr.gather(F, self.ALB, m * 3 + 1), dr.gather(F, self.ALB, m * 3 + 2))

    def _walk_from(self, sampler, ray, thr, st, on_contrib, active=None):
        active = B_(True) if active is None else B_(active)
        scene = self.scene; ctx = mi.BSDFContext()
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
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw; active &= dr.any(dr.neq(bw, 0.0))
            st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False)
            st['prev_obj_delta'] = sd & on_obj
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, st['ev1'], st['dmed'], st['prev_si'], st['prev_pdf'], st['prev_delta'], st['first'], st['prev_obj_delta'])
            dr.eval()
            if not dr.any(active):
                break

    # ------------------------------------------------------------------------------------------------ EXC (predeclared extension)
    def apply_exc_first(self, T, s):
        """Outgoing radiance of the dielectric sphere patches from the EXC operator T [NS*NB, NS*NB] applied to an incident field s
        [N, NB, 3] (irradiance per incident bin; uniform radiance within a bin) -> [NS, NB, 3]."""
        L = self.L; ns = C.SPH_NZ * C.SPH_NPHI
        assert (L.SNPHI, L.SNZ) == (C.SPH_NPHI, C.SPH_NZ), 'EXC is defined on the ECRO 8 x 4 sphere only'
        lin = (s[L.NRECT:L.NRECT + ns] / OMEGA_COS[None, :, None]).reshape(ns * C.NB, 3)
        return (T @ lin).reshape(ns, C.NB, 3)

    # ------------------------------------------------------------------------------------------------ masks
    def masks(self):
        """Primary-ray first-hit class at pixel centres: 0 object, 1 floor, 2 back, 3 left, 4 right, 5 ceiling, 6 light, -1 miss; hit points."""
        res = self.res; n = res * res; idx = dr.arange(U, n)
        px = mi.Point2f(F(idx % res) + 0.5, F(idx // res) + 0.5) / res
        ray, _ = self.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        si = self.scene.ray_intersect(ray)
        ri = self.rect_index(si); em = si.emitter(self.scene)
        cls = dr.select(ri >= 0, ri + 1, dr.select(dr.eq(si.shape, self.obj) & self.has_obj, I32(0), dr.select(dr.neq(em, None), I32(6), I32(-1))))
        cls = dr.select(si.is_valid(), cls, I32(-1))
        dr.eval(cls, si.p); dr.sync_thread()
        P = np.stack([np.asarray(si.p.x), np.asarray(si.p.y), np.asarray(si.p.z)], 1)
        return np.asarray(cls).reshape(res, res), P.reshape(res, res, 3)


DOMEGA_BIN = 2 * math.pi / C.NB     # every ECRO bin has the same solid angle (rings uniform in cos theta)
_zr = np.arange(C.NZ + 1) / C.NZ
OMEGA_COS = np.repeat(math.pi * (_zr[1:] ** 2 - _zr[:-1] ** 2) / C.NPHI, C.NPHI).astype(np.float32)   # cos-weighted solid angle per bin


def build_exc(kind='diel', samples=4096, seed=1190601, chunk_lanes=1 << 22):
    """EXC: excursion operator of an isolated smooth-dielectric sphere (geometry only: no room, no light; source-independent, linear,
    non-negative, invariant under translation of the sphere because its patches are attached to it). Estimated backward, with the
    table estimator's semantics (pt86 / build_table dielectric cells): for exit cell (i, d) a uniform point of sphere patch i and a
    uniform direction w of bin d (valid if w is on the outer side of the true surface normal), an observer ray from outside hits the
    point; the complete delta chain is sampled with the native BSDF (Fresnel choice; entry reflection included) until the path leaves
    the sphere at patch j along a direction w_l in incident bin b of patch j (pointing towards the light side). With the incident
    radiance taken uniform within an incident bin, L_in(j, b) = s[j, b] / OMEGA_COS[b], the excursion's outgoing radiance is
        Bq[i, d] = sum_(j, b) T[(i, d), (j, b)] * s[j, b] / OMEGA_COS[b]
    with T = the valid-sample mean of throughput * 1{path leaves through (j, b)}. Returns T [NS*NB, NS*NB] float32 and diagnostics."""
    cfg = {'object': C.sphere_cfg(kind, [0.0, 0.0, 0.0]), 'lights': []}
    L = C.Layout(cfg)
    ns = C.SPH_NZ * C.SPH_NPHI; nsb = ns * C.NB
    scene = mi.load_dict({'type': 'scene', 'object': {'type': 'sphere', 'center': [0.0, 0.0, 0.0], 'radius': C.R_SPH, 'bsdf': material(kind)}})
    FR = F(np.concatenate([L.PT[L.NRECT:], L.PB[L.NRECT:], L.PN[L.NRECT:]], 1).astype(np.float32).ravel())   # [ns, 9]
    acc = np.zeros(nsb * nsb, np.float64); cnt = np.zeros(nsb, np.float64); thr_sum = np.zeros(nsb, np.float64); lost = 0.0
    nch = max(1, -(-(nsb * samples) // chunk_lanes)); per = -(-samples // nch)
    ctx = mi.BSDFContext()

    def frame_of(j):
        g = lambda q: dr.gather(F, FR, j * 9 + q)
        return mi.Vector3f(g(0), g(1), g(2)), mi.Vector3f(g(3), g(4), g(5)), mi.Vector3f(g(6), g(7), g(8))

    def patch_of(q):
        iz = U(dr.clamp(dr.floor((q.y + 1.0) * 0.5 * C.SPH_NZ), 0, C.SPH_NZ - 1))
        ip = U(dr.clamp(dr.floor((dr.atan2(q.z, q.x) + math.pi) * (C.SPH_NPHI / TWO_PI)), 0, C.SPH_NPHI - 1))
        return iz * C.SPH_NPHI + ip

    for k in range(nch):
        n = nsb * per
        rng = Rng(seed * 7919 + k, n)
        lane = dr.arange(U, n); slot = lane // per; i = slot // C.NB; d = slot % C.NB
        ip = i % C.SPH_NPHI; iz = i // C.SPH_NPHI
        u2 = rng.next_2d()
        yy = (F(iz) + u2.y) * (2.0 / C.SPH_NZ) - 1.0; ph = (F(ip) + u2.x) * (TWO_PI / C.SPH_NPHI) - math.pi
        r = dr.safe_sqrt(1.0 - yy * yy); npnt = mi.Vector3f(r * dr.cos(ph), yy, r * dr.sin(ph)); p = npnt * C.R_SPH
        t, bv, nf = frame_of(i)
        wl = Ctx.dir_in_bin(d, rng.next_1d(), rng.next_1d())
        w = t * wl.x + bv * wl.y + nf * wl.z
        ok = dr.dot(w, npnt) > 1e-3
        ray = mi.Ray3f(p + w * 2e-3, -w)
        si = scene.ray_intersect(ray, ok)
        ok &= si.is_valid() & (dr.norm(si.p - p) < 1e-3)
        active = B_(ok); thr = F(1.0); en_slot = U(0); en_w = F(0.0); done = B_(False)
        for depth in range(MAXD):
            bsdf = si.bsdf(ray)
            bs, bw = bsdf.sample(ctx, si, rng.next_1d(), rng.next_2d(), active)
            thr = thr * bw[0]
            active &= dr.neq(bw[0], 0.0)
            ray = si.spawn_ray(si.to_world(bs.wo))
            si_n = scene.ray_intersect(ray, active)
            out = active & ~si_n.is_valid()
            q = si.p * (1.0 / C.R_SPH)
            j = patch_of(q)
            tj, bj, nj = frame_of(j)
            wl_ = ray.d
            b = Ctx.bin_of(dr.dot(wl_, tj), dr.dot(wl_, bj), dr.dot(wl_, nj))
            en_slot = dr.select(out, j * C.NB + b, en_slot); en_w = dr.select(out, thr, en_w); done |= out
            active &= si_n.is_valid()
            si = si_n
            rng.schedule_state(); dr.schedule(si, ray, thr, active, en_slot, en_w, done); dr.eval()
            if not dr.any(active):
                break
        val = dr.select(done, en_w, 0.0)
        dr.eval(val, en_slot, ok, active); dr.sync_thread()
        es = np.asarray(en_slot).astype(np.int64); sl = np.repeat(np.arange(nsb, dtype=np.int64), per)
        v = np.asarray(val, np.float64)
        acc += np.bincount(sl * nsb + es, weights=v, minlength=nsb * nsb)
        cnt += np.bincount(sl, weights=np.asarray(ok, np.float64), minlength=nsb)
        thr_sum += np.bincount(sl, weights=v, minlength=nsb)
        lost += float(np.asarray(active, np.float64).sum())
        del rng
    T = acc.reshape(nsb, nsb) / np.maximum(cnt, 1)[:, None]
    tsum = thr_sum / np.maximum(cnt, 1)
    return T.astype(np.float32), {'samples': per * nch, 'valid_frac': float(cnt.sum() / (nsb * per * nch)), 'lanes_inside_after_maxd': lost,
                                  'row_throughput_min': float(tsum[cnt > 0].min()), 'row_throughput_max': float(tsum[cnt > 0].max()),
                                  'row_throughput_mean': float(tsum[cnt > 0].mean())}
