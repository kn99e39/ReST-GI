"""Scoped Dr.Jit control for the existing exterior pt86 estimator."""

import numpy as np

from scope135b import CA, W, replacement


def inputs(o, d):
    # The original FP32 OptiX boundary and lane layout remain intact.
    def packed(a):
        return [W.F(np.ascontiguousarray(a[:, i], np.float32)) for i in range(3)]

    return W.mi.Ray3f(W.mi.Point3f(*packed(o)), W.mi.Vector3f(*packed(d)))


def output(light, cls):
    return np.stack([np.array(light[i], np.float64) for i in range(3)], -1), np.array(cls, np.int64)


def recorded_walk(scene, obj_ptr, o, d, seed, depth=W.MAXD):
    mi, dr = W.mi, W.dr
    if not len(o) or depth == 0:
        return np.zeros((len(o), 3), np.float64), np.full(len(o), -1, np.int64)
    bctx = mi.BSDFContext()
    sampler = W.TD.Rng(seed, len(o))
    ray = inputs(o, d)
    thr, light = mi.Spectrum(1), mi.Spectrum(0)
    active = dr.full(mi.Bool, True, len(o))
    cls, k = dr.full(mi.Int32, -1, len(o)), dr.full(mi.UInt32, 0, len(o))
    # The D01 film scatter keeps LoopRecord disabled. Only this independent
    # per-exit continuation is recorded, without accumulations into shared pixels.
    with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
        wave = mi.Loop("WL135B exterior pt86", lambda: (ray, thr, light, active, cls, k, sampler.r))
        wave.set_max_iterations(depth)
        while wave(active & (k < depth)):
            si = scene.ray_intersect(ray, active)
            em = si.emitter(scene, active)
            first = dr.select(si.is_valid(), dr.select(dr.neq(em, None), mi.Int32(2),
                              dr.select(dr.eq(si.shape, obj_ptr), mi.Int32(0), mi.Int32(1))), mi.Int32(-1))
            cls = dr.select(dr.eq(k, 0), first, cls)
            active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
            bsdf = si.bsdf(ray)
            act = active & ~mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
            wo = si.to_local(dsn.d)
            act &= wo.z > 1e-6
            fv = bsdf.eval(bctx, si, wo, act)
            light = light + dr.select(act & (dsn.pdf > 0), thr * fv * emw, 0.0)
            bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
            ray = si.spawn_ray(si.to_world(bs.wo))
            k += 1
        dr.eval(light, cls)
    return output(light, cls)


continuation = replacement(CA.continuation, (
    ("W.walk_pt86(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)",
     "recorded_walk(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)"),
), recorded_walk=recorded_walk)
