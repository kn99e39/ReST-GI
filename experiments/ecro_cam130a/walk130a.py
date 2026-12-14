"""WL130A Dr.Jit walkers on the active scene (Mitsuba 3.5.1 cuda_ad_rgb; tracer_d01 conventions, Python loops, evaluated scatters).

render_n_split  tracer_d01.Ctx.render_b (pt86 rules) with identical sampling, split by the class of the first camera hit:
                room / emitter / miss -> N_room [res, res, 4, 3] (events 1, 2, 3+, total), optical domain -> N_obj [res, res, 3].
                N_room + N_obj equals render_b for the same seed (tests130a).
walk_pt86       the same pt86 rules from arbitrary rays (exit rays of the camera-side optical excursion): per-lane radiance [n, 3]
                (no emission at hits; the emitter seen by the ray itself is added by the caller) and the Dr.Jit first-hit class.
qd_camera       component reference (independent of the response): MIS path tracing equivalent to Mitsuba 'path' (tracer_d01
                camera() structure) with Beer attenuation on segments inside a tinted sphere (homogeneous absorbing interior, as
                Mitsuba volpath with albedo 0). Contributions are tagged by the class of the camera's first hit and, for
                optical-domain-first paths, by the first optical excursion: R (exterior reflection), T0 / T1 / T2+ (transmitted
                exit after k = 0 / 1 / >= 2 internal reflections). Buckets QB.
"""
import math
import numpy as np

import scene130a as SC

TD, mi, dr = SC.TD, SC.mi, SC.dr
F, U, I32, B_ = mi.Float, mi.UInt32, mi.Int32, mi.Bool
MAXD = TD.MAXD
QB = ('total', 'emit', 'room', 'R', 'T0', 'T1', 'T2p', 'unclassified')
NQ = len(QB)


def render_n_split(ctx, spp, seed, chunk=64, depth=MAXD):
    res = ctx.res; n_pix = res * res; scene = ctx.scene; bctx = mi.BSDFContext()
    acc = np.zeros((n_pix * 5, 3), np.float64); done = 0; launch = 0
    while done < spp:
        b = min(chunk, spp - done); n = n_pix * b
        sampler = TD.Rng(seed * 1000003 + launch, n)
        idx = dr.arange(U, n); pix = idx // b
        px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
        ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        buf = dr.zeros(F, n_pix * 5 * 3); dr.eval(buf); thr = mi.Spectrum(1.0); active = B_(True); objf = B_(False)
        for k in range(1, depth + 1):
            si = scene.ray_intersect(ray, active)
            if k == 1:
                objf = si.is_valid() & dr.eq(si.shape, ctx.obj) & ctx.has_obj
            em = si.emitter(scene, active)
            active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            act = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
            wo = si.to_local(dsn.d)
            act &= wo.z > 1e-6
            fv = bsdf.eval(bctx, si, wo, act)
            v = dr.select(act & (dsn.pdf > 0), thr * fv * emw, 0.0)
            e = min(k, 3) - 1
            ar = act & ~objf; ao = act & objf
            TD.scatter_add(buf, [(v[c], (pix * 5 + e) * 3 + c, ar) for c in range(3)] + [(v[c], (pix * 5 + 3) * 3 + c, ar) for c in range(3)]
                           + [(v[c], (pix * 5 + 4) * 3 + c, ao) for c in range(3)])
            bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state(); dr.schedule(ray, thr, active, objf); dr.eval()
            if not dr.any(active):
                break
        acc += np.array(buf, np.float64).reshape(-1, 3); done += b; launch += 1
    a = (acc / spp).reshape(res, res, 5, 3)
    return a[..., :4, :], a[..., 4, :]


def walk_pt86(scene, obj_ptr, o, d, seed, depth=MAXD):
    """o, d: numpy [n, 3] (world). Returns (L [n, 3] float64, cls [n] int: -1 miss, 0 optical domain, 1 room, 2 emitter)."""
    n = o.shape[0]
    bctx = mi.BSDFContext()
    sampler = TD.Rng(seed, n)
    ray = mi.Ray3f(mi.Point3f(*[F(np.ascontiguousarray(o[:, i], np.float32)) for i in range(3)]),
                   mi.Vector3f(*[F(np.ascontiguousarray(d[:, i], np.float32)) for i in range(3)]))
    thr = mi.Spectrum(1.0); active = B_(True); L = mi.Spectrum(0.0); cls = I32(-1)
    for k in range(depth):
        si = scene.ray_intersect(ray, active)
        em = si.emitter(scene, active)
        if k == 0:
            cls = dr.select(si.is_valid(), dr.select(dr.neq(em, None), I32(2), dr.select(dr.eq(si.shape, obj_ptr), I32(0), I32(1))), I32(-1))
        active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
        bsdf = si.bsdf(ray)
        is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
        act = active & ~is_delta
        dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
        wo = si.to_local(dsn.d)
        act &= wo.z > 1e-6
        fv = bsdf.eval(bctx, si, wo, act)
        L = L + dr.select(act & (dsn.pdf > 0), thr * fv * emw, 0.0)
        bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
        thr = thr * bw
        active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
        ray = si.spawn_ray(si.to_world(bs.wo))
        sampler.schedule_state(); dr.schedule(ray, thr, active, L, cls); dr.eval()
        if not dr.any(active):
            break
    out = np.stack([np.array(L[c], np.float64) for c in range(3)], -1)
    return out, np.array(cls, np.int64)


def _tag_t(kint):
    return U(2) + dr.minimum(kint, U(2))


def qd_camera(ctx, spp, seed, sigma=None, chunk=16, depth=MAXD):
    """[res, res, NQ, 3] per-pixel means of the tagged reference decomposition (QB)."""
    res = ctx.res; n_pix = res * res; scene = ctx.scene; bctx = mi.BSDFContext()
    acc = np.zeros((n_pix * NQ, 3), np.float64); done = 0; launch = 0
    sig = mi.Color3f(*[float(s) for s in sigma]) if sigma is not None and max(sigma) > 0 else None
    while done < spp:
        b = min(chunk, spp - done); n = n_pix * b
        sampler = TD.Rng(seed * 1000003 + launch, n)
        idx = dr.arange(U, n); pix = idx // b
        px = mi.Point2f(F(pix % res) + sampler.next_1d(), F(pix // res) + sampler.next_1d()) / res
        ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        buf = dr.zeros(F, n_pix * NQ * 3); dr.eval(buf)
        thr = mi.Spectrum(1.0); active = B_(True)
        prev_si = dr.zeros(mi.SurfaceInteraction3f); prev_pdf = F(1.0); prev_delta = B_(True); first = B_(True)
        cls1 = U(0); tag = U(0); exc = B_(False); kint = U(0); inside = B_(False)

        def put(val, bucket, mask):
            items = []
            for c in range(3):
                items.append((val[c], (pix * NQ) * 3 + c, mask))
                items.append((val[c], (pix * NQ + bucket) * 3 + c, mask))
            TD.scatter_add(buf, items)

        def bucket_of(c1, tg):
            ob = dr.select(tg > 0, U(2) + tg, U(7))
            return dr.select(dr.eq(c1, 2), U(1), dr.select(dr.eq(c1, 3), ob, U(2)))

        for k in range(depth):
            si = scene.ray_intersect(ray, active)
            if sig is not None:
                att = dr.exp(-sig * si.t)
                thr = dr.select(active & inside & si.is_valid(), thr * att, thr)
            em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
            on_obj = active & si.is_valid() & dr.eq(si.shape, ctx.obj) & ctx.has_obj
            if k == 0:
                cls1 = dr.select(hit_em, U(2), dr.select(on_obj, U(3), U(1)))
                exc = on_obj
            ds = mi.DirectionSample3f(scene, si, prev_si)
            pdf_l = scene.pdf_emitter_direction(prev_si, ds, ~prev_delta & ~first)
            w_b = dr.select(prev_delta | first, 1.0, prev_pdf / dr.maximum(prev_pdf + pdf_l, 1e-30))
            put(thr * em.eval(si, hit_em) * w_b, bucket_of(cls1, tag), hit_em)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            outside_v = si.wi.z > 0
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            wo_l = si.to_local(dsn.d)
            fv, pdf_b = bsdf.eval_pdf(bctx, si, wo_l, act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            nee_tag = dr.select(exc & on_obj, dr.select(outside_v, U(1), _tag_t(kint)), tag)
            put(thr * fv * emw * w_l, bucket_of(cls1, nee_tag), act_nee & (dsn.pdf > 0))
            bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
            sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0))
            trans = (bs.wo.z * si.wi.z) < 0
            ie = active & exc & on_obj
            odd = active & exc & ~on_obj                       # excursion left the domain without an interface event (numerical)
            tag = dr.select(ie & outside_v & ~trans, U(1), tag)
            tag = dr.select(ie & ~outside_v & trans, _tag_t(kint), tag)
            kint = dr.select(ie & ~outside_v & ~trans, kint + 1, kint)
            exc = exc & ~(ie & (outside_v ^ trans)) & ~odd
            inside = active & on_obj & (bs.wo.z < 0)
            prev_si = si; prev_pdf = bs.pdf; prev_delta = sd; first = B_(False)
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state()
            dr.schedule(ray, thr, active, prev_si, prev_pdf, prev_delta, cls1, tag, exc, kint, inside)
            dr.eval()
            if not dr.any(active):
                break
        acc += np.array(buf, np.float64).reshape(-1, 3); done += b; launch += 1
        del buf, sampler
    return (acc / spp).reshape(res, res, NQ, 3)
