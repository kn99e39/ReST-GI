"""XDT Stage B: physical HIGH oracle on the ECRO table interface for fixtures B / C (Mitsuba 3.5.1 cuda_ad_rgb, native BSDFs).

Patch layout (geometry only, ECRO-like density):
  floor  y = 0, x, z in [-3, 3]: square cells of side h (coarse h = 0.25 m ~ the WL86 / WL101 coarse density; refined h = 0.0625 m =
         the 4 x 4 sub-cell refinement of WL113 / WL115)
  sphere equal-area lat-long patches: coarse 3 bands (uniform in cos polar) x 4 sectors = 12; refined 12 x 16 = 192
  frame  n = patch normal (sphere: at the patch centre), t = projection of the world axis least aligned with n, b = n x t;
  bins   ECRO 4 rings uniform in cos theta x 16 azimuth sectors on the patch-local FRONT hemisphere; z < 0 clamps to ring 0 (ECRO bin_of)
Counting rule R1 (one entry-to-exit excursion through the dielectric = one event), camera numbering: LOW = events 1, 2; HIGH = 3+.
Oracle: B[p, b] = mean over points x in p and directions w in b (both uniform; w uniform in solid angle) of the radiance leaving x
toward w carried by probe events >= 2 (= camera events >= 3), estimated by probe walks started at x with view direction w; REACH
family only (NEE-reachable: the vertex before the light is non-delta), the UNREACH family stored separately.
Readout (ECRO contract): camera path to the R1 event-2 vertex x2; HIGH = throughput(at x2) * B[patch(x2), bin(x2 -> previous vertex)].
True HIGH: the same camera walk continued, contributions at R1 events >= 3 (REACH / UNREACH), from tracer_xdt's estimator.
  python oracle_xdt.py build OUT FIX VARIANT LEVEL SAMPLES SEED          LEVEL in coarse, fine
  python oracle_xdt.py readout OUT FIX VARIANT TABLE_TAG SPP SEED         (TABLE_TAG e.g. B_diel_coarse; writes readout + true HIGH)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import mitsuba as mi
import drjit as dr

mi.set_variant('cuda_ad_rgb')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures_xdt as F  # noqa: E402

UInt32, Int32, Float, Bool = mi.UInt32, mi.Int32, mi.Float, mi.Bool
MAXD = 64
LEVELS = {'coarse': (0.25, 3, 4), 'fine': (0.0625, 12, 16)}
RAD = 0.25


def layout(fix, variant, level):
    h, nb, ns = LEVELS[level]
    off = 0.15 if variant == 'moved' else 0.0
    c = np.array([off, 0.40, 0.0])
    nf = int(round(6.0 / h))
    P = []                                       # per patch: kind, centre, normal, tangent, area
    for ix in range(nf):
        for iz in range(nf):
            P.append((0, [-3 + (ix + .5) * h, 0, -3 + (iz + .5) * h], [0, 1, 0], [1, 0, 0], h * h))
    for i in range(nb):
        for j in range(ns):
            y = 1 - 2 * (i + .5) / nb; ph = 2 * math.pi * (j + .5) / ns; r = math.sqrt(max(1 - y * y, 0))
            n = np.array([r * math.cos(ph), y, r * math.sin(ph)])
            ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
            P.append((1, (c + RAD * n).tolist(), n.tolist(), t.tolist(), 4 * math.pi * RAD ** 2 / (nb * ns)))
    kind = np.array([p[0] for p in P]); cen = np.array([p[1] for p in P]); nrm = np.array([p[2] for p in P]); tan = np.array([p[3] for p in P])
    return {'h': h, 'nf': nf, 'nb': nb, 'ns': ns, 'centre': c, 'kind': kind, 'cen': cen, 'n': nrm, 't': tan, 'b': np.cross(nrm, tan), 'N': len(P)}


def patch_of(L, si, is_floor, is_obj):
    """patch id of a hit (floor grid / sphere lat-long), -1 elsewhere."""
    h, nf = L['h'], L['nf']
    ix = dr.clip(Int32(dr.floor((si.p.x + 3) / h)), 0, nf - 1); iz = dr.clip(Int32(dr.floor((si.p.z + 3) / h)), 0, nf - 1)
    pf = ix * nf + iz
    c = L['centre']; q = (si.p - mi.Point3f(*c)) / RAD
    i = dr.clip(Int32(dr.floor((1 - q.y) / 2 * L['nb'])), 0, L['nb'] - 1)
    ang = dr.atan2(q.z, q.x); ang = dr.select(ang < 0, ang + 2 * math.pi, ang)
    j = dr.clip(Int32(dr.floor(ang / (2 * math.pi) * L['ns'])), 0, L['ns'] - 1)
    ps = nf * nf + i * L['ns'] + j
    return dr.select(is_floor, pf, dr.select(is_obj, ps, -1))


def bin_of(L, pid, w):
    pidc = UInt32(dr.maximum(pid, 0))
    n = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['n'][:, k].astype(np.float32)) for k in range(3)]), pidc)
    t = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['t'][:, k].astype(np.float32)) for k in range(3)]), pidc)
    b = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['b'][:, k].astype(np.float32)) for k in range(3)]), pidc)
    z = dr.dot(w, n); x = dr.dot(w, t); y = dr.dot(w, b)
    ring = dr.clip(Int32(dr.floor(dr.maximum(z, 0) * 4)), 0, 3)          # uniform in cos theta; z < 0 -> ring 0 (ECRO clamp)
    ang = dr.atan2(y, x); ang = dr.select(ang < 0, ang + 2 * math.pi, ang)
    sec = dr.clip(Int32(dr.floor(ang / (2 * math.pi) * 16)), 0, 15)
    return ring * 16 + sec


def shape_handles(scene):
    d = {s.id(): mi.ShapePtr(s) for s in scene.shapes()}
    return d['object'], d['floor']


def walk(scene, obj, sampler, ray, thr, ev1, prev_obj_delta, active, on_contrib, on_event=None):
    """R1 walk (MIS like Mitsuba 'path'); on_contrib(val, ev, fam, mask); on_event(si, ray, ev, mask) -> mask of lanes to stop."""
    ctx = mi.BSDFContext()
    prev_delta = Bool(True); prev_si = dr.zeros(mi.SurfaceInteraction3f); prev_pdf = Float(1.0)
    first = Bool(True)
    for depth in range(MAXD):
        si = scene.ray_intersect(ray, active)
        em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
        ds = mi.DirectionSample3f(scene, si, prev_si)
        pdf_l = scene.pdf_emitter_direction(prev_si, ds, ~prev_delta & ~first)
        w_b = dr.select(prev_delta | first, 1.0, prev_pdf / dr.maximum(prev_pdf + pdf_l, 1e-30))
        on_contrib(thr * em.eval(si, hit_em) * w_b, ev1, prev_delta, hit_em & ~first)
        active &= si.is_valid() & ~hit_em
        bsdf = si.bsdf(ray)
        is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta); is_obj = dr.eq(si.shape, obj)
        merge = is_delta & is_obj & prev_obj_delta
        ev1 = dr.select(active & ~merge, ev1 + 1, ev1)
        if on_event is not None:
            stop = on_event(si, ray, ev1, active & ~merge)
            active &= ~stop
        act_nee = active & ~is_delta
        dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
        fv, pdf_b = bsdf.eval_pdf(ctx, si, si.to_local(dsn.d), act_nee)
        w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
        on_contrib(thr * fv * emw * w_l, ev1, Bool(False), act_nee & (dsn.pdf > 0))
        bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
        sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
        thr *= bw; active &= dr.any(dr.neq(bw, 0.0))
        prev_si = si; prev_pdf = bs.pdf; prev_delta = sd; prev_obj_delta = sd & is_obj; first = Bool(False)
        ray = si.spawn_ray(si.to_world(bs.wo))
        # evaluate the loop state every depth: small per-depth kernels reused across depths (no 64-depth mega-kernel compile)
        sampler.schedule_state(); dr.schedule(ray, thr, active, ev1, prev_delta, prev_obj_delta, prev_si, prev_pdf); dr.eval()
        if not dr.any(active):
            break


def build(fix, variant, level, samples, seed, chunk_lanes=1 << 23):
    scene = mi.load_dict(F.scene_dict(fix, variant, 'path', 1, seed, 64, 'area'))
    obj, floor = shape_handles(scene); L = layout(fix, variant, level)
    ncell = L['N'] * 64; total = ncell * samples
    acc = np.zeros((ncell, 2, 3), np.float64)
    nchunk = max(1, -(-total // chunk_lanes)); per = -(-samples // nchunk)
    for k in range(nchunk):
        n = ncell * per
        sampler = mi.load_dict({'type': 'independent'}); sampler.seed(seed * 7919 + k, n)
        idx = dr.arange(UInt32, n); cell = idx // per; pid = cell // 64; bn = cell % 64
        kind = dr.gather(UInt32, UInt32(L['kind'].astype(np.uint32)), pid)
        # point on the patch
        u = sampler.next_2d()
        cen = dr.gather(mi.Point3f, mi.Point3f(*[Float(L['cen'][:, j].astype(np.float32)) for j in range(3)]), pid)
        h = L['h']
        pfl = mi.Point3f(cen.x + (u.x - .5) * h, 0.0, cen.z + (u.y - .5) * h)
        i_b = Float(UInt32(dr.maximum(Int32(pid) - L['nf'] ** 2, 0)) // L['ns'])
        j_s = Float(UInt32(dr.maximum(Int32(pid) - L['nf'] ** 2, 0)) % L['ns'])
        yy = 1 - 2 * (i_b + u.x) / L['nb']; ph = 2 * math.pi * (j_s + u.y) / L['ns']; rr = dr.safe_sqrt(1 - yy * yy)
        nsph = mi.Vector3f(rr * dr.cos(ph), yy, rr * dr.sin(ph))
        psp = mi.Point3f(*L['centre']) + RAD * nsph
        p = dr.select(dr.eq(kind, 0), pfl, psp)
        # direction uniform in the bin (patch frame)
        v = sampler.next_2d()
        ring = Float(bn // 16); sec = Float(bn % 16)
        z = (ring + v.x) / 4; phi = 2 * math.pi * (sec + v.y) / 16; s_ = dr.safe_sqrt(1 - z * z)
        nn = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['n'][:, j].astype(np.float32)) for j in range(3)]), pid)
        tt = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['t'][:, j].astype(np.float32)) for j in range(3)]), pid)
        bb = dr.gather(mi.Vector3f, mi.Vector3f(*[Float(L['b'][:, j].astype(np.float32)) for j in range(3)]), pid)
        w = tt * (s_ * dr.cos(phi)) + bb * (s_ * dr.sin(phi)) + nn * z
        # observer-side ray that lands on p from direction w (ECRO probe: radiance leaving p toward w)
        ray = mi.Ray3f(p + w * 1e-3, -w)
        front = dr.eq(kind, 0) | (dr.dot(w, nsph) > 1e-4)   # leaving the outer surface at p; otherwise no exitant radiance (counts 0)
        buf = dr.zeros(Float, ncell * 2 * 3)

        def contrib(val, ev, fam_delta, mask):
            m = mask & (ev >= 2)                     # probe events >= 2 = camera events >= 3 (HIGH)
            fam = UInt32(dr.select(fam_delta, 1, 0))
            base = (cell * 2 + fam) * 3
            for c in range(3):
                dr.scatter_reduce(dr.ReduceOp.Add, buf, val[c], base + c, m)
        walk(scene, obj, sampler, ray, mi.Spectrum(1.0), UInt32(0), Bool(False), front, contrib)
        acc += np.array(buf, np.float64).reshape(ncell, 2, 3)
        del buf
    B = (acc / (per * nchunk)).reshape(L['N'], 64, 2, 3).astype(np.float32)
    return B, L


def readout(fix, variant, tab, L, spp, seed, res=256, chunk=128):
    scene = mi.load_dict(F.scene_dict(fix, variant, 'path', chunk, seed, res, 'area'))
    obj, floor = shape_handles(scene); sensor = scene.sensors()[0]
    T = Float(tab[:, :, 0, :].reshape(-1).astype(np.float32))        # REACH table [N, 64, 3]
    TU = Float(tab[:, :, 1, :].reshape(-1).astype(np.float32))       # UNREACH table
    acc = np.zeros((res * res, 6), np.float64)                        # readout REACH rgb, true HIGH REACH (cols 3..5) ; unreach separately
    accu = np.zeros((res * res, 6), np.float64)
    miss = 0.0
    for k in range(spp // chunk):
        n = res * res * chunk
        sampler = mi.load_dict({'type': 'independent'}); sampler.seed(seed * 100003 + k, n)
        idx = dr.arange(UInt32, n); pix = idx // chunk
        px = mi.Point2f(Float(pix % res) + sampler.next_1d(), Float(pix // res) + sampler.next_1d()) / res
        ray, _ = sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        bufR = dr.zeros(Float, res * res * 6); bufU = dr.zeros(Float, res * res * 6); bufM = dr.zeros(Float, 1)
        thr_state = {'thr': None}

        def contrib(val, ev, fam_delta, mask):     # true HIGH (camera events >= 3) by family
            m = mask & (ev >= 3)
            for c in range(3):
                dr.scatter_reduce(dr.ReduceOp.Add, bufR, val[c], pix * 6 + 3 + c, m & ~fam_delta)
                dr.scatter_reduce(dr.ReduceOp.Add, bufU, val[c], pix * 6 + 3 + c, m & fam_delta)
        walk_readout(scene, obj, floor, sampler, ray, L, T, TU, pix, bufR, bufU, bufM, contrib)
        acc += np.array(bufR, np.float64).reshape(-1, 6); accu += np.array(bufU, np.float64).reshape(-1, 6); miss += float(bufM[0])
    return (acc / spp).reshape(res, res, 6), (accu / spp).reshape(res, res, 6), miss / (spp * res * res)


def walk_readout(scene, obj, floor, sampler, ray, L, T, TU, pix, bufR, bufU, bufM, contrib):
    """camera walk: at the R1 event-2 vertex read the tables (readout), and keep walking for the true HIGH."""
    ctx = mi.BSDFContext()
    thr = mi.Spectrum(1.0); active = Bool(True); ev1 = UInt32(0); prev_obj_delta = Bool(False)
    prev_delta = Bool(True); prev_si = dr.zeros(mi.SurfaceInteraction3f); prev_pdf = Float(1.0); first = Bool(True)
    for depth in range(MAXD):
        si = scene.ray_intersect(ray, active)
        em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
        ds = mi.DirectionSample3f(scene, si, prev_si)
        pdf_l = scene.pdf_emitter_direction(prev_si, ds, ~prev_delta & ~first)
        w_b = dr.select(prev_delta | first, 1.0, prev_pdf / dr.maximum(prev_pdf + pdf_l, 1e-30))
        contrib(thr * em.eval(si, hit_em) * w_b, ev1, prev_delta, hit_em & ~first)
        active &= si.is_valid() & ~hit_em
        bsdf = si.bsdf(ray)
        is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta); is_obj = dr.eq(si.shape, obj); is_floor = dr.eq(si.shape, floor)
        merge = is_delta & is_obj & prev_obj_delta
        newev = active & ~merge
        ev1 = dr.select(newev, ev1 + 1, ev1)
        at2 = newev & dr.eq(ev1, 2)
        pid = patch_of(L, si, is_floor, is_obj)
        ok = at2 & (pid >= 0)
        bn = bin_of(L, pid, -ray.d)
        cell = UInt32(dr.maximum(pid, 0)) * 64 + UInt32(bn)
        for c in range(3):
            vR = thr[c] * dr.gather(Float, T, cell * 3 + c, ok)
            vU = thr[c] * dr.gather(Float, TU, cell * 3 + c, ok)
            dr.scatter_reduce(dr.ReduceOp.Add, bufR, vR, pix * 6 + c, ok)
            dr.scatter_reduce(dr.ReduceOp.Add, bufU, vU, pix * 6 + c, ok)
        dr.scatter_reduce(dr.ReduceOp.Add, bufM, Float(1.0), UInt32(0), at2 & (pid < 0))
        act_nee = active & ~is_delta
        dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
        fv, pdf_b = bsdf.eval_pdf(ctx, si, si.to_local(dsn.d), act_nee)
        w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
        contrib(thr * fv * emw * w_l, ev1, Bool(False), act_nee & (dsn.pdf > 0))
        bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
        sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
        thr *= bw; active &= dr.any(dr.neq(bw, 0.0))
        prev_si = si; prev_pdf = bs.pdf; prev_delta = sd; prev_obj_delta = sd & is_obj; first = Bool(False)
        ray = si.spawn_ray(si.to_world(bs.wo))
        # evaluate the loop state every depth: small per-depth kernels reused across depths (no 64-depth mega-kernel compile)
        sampler.schedule_state(); dr.schedule(ray, thr, active, ev1, prev_delta, prev_obj_delta, prev_si, prev_pdf); dr.eval()
        if not dr.any(active):
            break


if __name__ == '__main__':
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'build':
        fix, var, level, samples, seed = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
        fn = out / f'table_{fix}_{var}_{level}_s{seed}.npz'
        if not fn.exists():
            t0 = time.perf_counter(); B, L = build(fix, var, level, samples, seed)
            np.savez_compressed(fn, B=B, kind=L['kind'], cen=L['cen'], n=L['n'], t=L['t'], samples=samples)
            print('BUILD', fn.name, round(time.perf_counter() - t0, 1), B.shape, float(B[..., 0, :].mean()), flush=True)
    elif sys.argv[1] == 'readout':
        fix, var, tabtag, spp, seed = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
        tf = out / f'table_{tabtag}.npz'; level = 'fine' if '_fine' in tabtag else 'coarse'
        L = layout(fix, var, level)                              # the layout of the CURRENT geometry (patch lookup), table may be stale
        z = np.load(tf); assert z['B'].shape[0] == L['N']
        fn = out / f'readout_{fix}_{var}_with_{tabtag}_spp{spp}_s{seed}.npz'
        if not fn.exists():
            t0 = time.perf_counter(); R_, U_, miss = readout(fix, var, z['B'], L, spp, seed)
            np.savez_compressed(fn, reach=R_, unreach=U_, miss=miss)
            print('READOUT', fn.name, round(time.perf_counter() - t0, 1), 'miss', miss, 'readout', float(R_[..., :3].mean()), 'true', float(R_[..., 3:].mean()), flush=True)
