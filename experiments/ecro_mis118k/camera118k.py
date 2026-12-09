"""Restricted BMW27 camera integral with Balance MIS and historical event ownership."""

import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
REPO = HOME / "rest_high118e/repo"
sys.path.insert(0, str(REPO / "experiments/ecro_high118e"))
import trace118e as T

T.configure("bmw")
mi, dr, U = T.mi, T.dr, T.U
DEPTH = 96
HIGH = ("h", "c7_12", "c13_24", "c25_48", "c49_96")


def balance(a, b):
    return dr.select(a > 0, a / (a + b), 0.)


def trace(ctx, ray, rng, depth=DEPTH, strategy="balance"):
    """Return per-path event buckets, directly visible emission and strategy sums.

    The physical integral uses the historical valid surface and front-hemisphere
    NEE domain. Delta and null transport can continue as in the inherited path
    tracer, but delta/null direct connections are outside its scatter integral.
    """
    ranges = T.fast._bucket_ranges("cam", depth)
    scene = ctx.scene
    sampled_light = strategy != "bsdf"
    sampled_hit = strategy != "nee"
    n = dr.width(ray)
    flags = mi.BSDFFlags.Delta | mi.BSDFFlags.Null

    def cond(ray, throughput, active, rng, k, previous, pdf_bsdf, eligible, e0, nee, hits, *buckets):
        return active & (k <= depth + sampled_hit)

    def add(buckets, contribution, event):
        return [buf + dr.select((event >= lo) & (event <= hi), contribution, 0.)
                for buf, (_, lo, hi) in zip(buckets, ranges)]

    def body(ray, throughput, active, rng, k, previous, pdf_bsdf, eligible, e0, nee, hits, *buckets):
        si = scene.ray_intersect(ray, active)
        first = active & (k == 1)
        emission = si.emitter(scene, first).eval(si, first)
        e0 += dr.select(first, emission, 0.)
        if sampled_hit:
            hit = active & eligible & si.is_valid()
            ref = dr.zeros(mi.Interaction3f)
            ref.p = previous
            ds = mi.DirectionSample3f(scene, si, ref)
            pl = scene.pdf_emitter_direction(ref, ds, hit)
            wb = 1. if strategy == "bsdf" else balance(pdf_bsdf, pl)
            hit_term = dr.select(hit, throughput * si.emitter(scene, hit).eval(si, hit) * wb, 0.)
            buckets = add(buckets, hit_term, k - 1)
            hits += hit_term
        si, valid_surface = ctx.orient(si, ray)
        active &= valid_surface & (si.wi.z > 1e-6) & (k <= depth)
        bsdf = si.bsdf()
        light_random = mi.Point2f(rng.next_float32(), rng.next_float32())
        if sampled_light:
            ds, ew = scene.sample_emitter_direction(si, light_random, True, active)
            wo = si.to_local(ds.d)
            visible = active & (ds.pdf > 0) & (wo.z > 1e-6)
            wo = dr.select(visible, wo, mi.Vector3f(0, 0, 1))
            if strategy == "nee":
                c = bsdf.eval(ctx.bctx, si, wo, visible) * ew
            else:
                value, pb = bsdf.eval_pdf(ctx.bctx, si, wo, visible)
                c = value * ew * dr.select(ds.delta, 1., balance(ds.pdf, pb))
            direct = dr.select(visible, throughput * c, 0.)
            buckets = add(buckets, direct, k)
            nee += direct
        more = active & ((k < depth) | sampled_hit)
        bs, weight = bsdf.sample(ctx.bctx, si, rng.next_float32(),
                                 mi.Point2f(rng.next_float32(), rng.next_float32()), more)
        valid = more & (bs.pdf > 0) & (dr.max(weight) > 0)
        eligible = valid & ~mi.has_flag(bs.sampled_type, flags) & (bs.wo.z > 1e-6)
        ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
        return (ray, throughput * dr.select(valid, weight, 0.), valid, rng, k + 1,
                mi.Point3f(si.p), mi.Float(bs.pdf), eligible, e0, nee, hits, *buckets)

    state = dr.while_loop(
        (mi.Ray3f(ray), mi.Color3f(1), dr.full(mi.Bool, True, n), rng, dr.full(U, 1, n),
         mi.Point3f(0), mi.Float(0), mi.Bool(False), *(mi.Color3f(0) for _ in range(3 + len(ranges)))),
        cond, body, mode="symbolic")
    return {**{key: v for (key, _, _), v in zip(ranges, state[11:])},
            **dict(zip(("e0", "direct_nee", "direct_bsdf"), state[8:11]))}


class NativeDomain:
    """Historical scene intersection and orientation, with no radiance-table access."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.scene = ctx.scene
        self.bctx = ctx.bctx

    def orient(self, si, ray):
        sid = self.ctx.shape_id(si)
        pid, front = self.ctx.patch_of(si, sid, -ray.d)
        si.n = dr.select(front, si.n, -si.n)
        si.sh_frame = mi.Frame3f(dr.select(front, si.sh_frame.n, -si.sh_frame.n))
        si.wi = si.to_local(-ray.d)
        return si, si.is_valid() & (pid >= 0)


def sums(buffers, pixel, resolution):
    n = resolution[0] * resolution[1]
    dr.eval(list(buffers.values()))
    return {k: T.scatter(v, pixel, n).reshape(resolution[1], resolution[0], 3)
            for k, v in buffers.items()}


def rgb_values(colours):
    dr.eval(list(colours.values()))
    return {k: T.rgb(v).astype(np.float64) for k, v in colours.items()}
