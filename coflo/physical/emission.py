"""Emission: light-side packet emission and camera-side direct-light sampling (next-event estimation).

Point and spot lights carry radiant intensity rgb [W/sr] inside their cone (cos_cutoff, clamped to -1 for
isotropic lights); finite-area emitters are the Mitsuba scene's area emitters. Both kinds are sampled through
the same interfaces, so the transport above them does not depend on the source type.
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np

RAY_EPSILON = 1e-4


class Packets:
    """World-space flux packets in transit: origin, unit travel direction, RGB flux [W]."""

    def __init__(self, origin, direction, flux):
        self.origin, self.direction, self.flux = origin, direction, flux


def _spot_values(adapter):
    """The numbers of the adapter's spots as Dr.Jit variables, one dict a spot: position, axis, intensity, cosine of
    the cone, emitted power. As constants of the kernels they would make every edit of a light compile the source's and
    the camera's kernels again. Kept with the adapter as long as it lists the same spots."""
    kept = adapter.__dict__.get("_spot_values")
    if kept is None or kept[0] is not adapter.spots:
        three = lambda kind, v: kind(*(dr.opaque(mi.Float, float(x)) for x in v))
        out = []
        for s in adapter.spots:
            cc = max(float(s["cos_cutoff"]), -1.)
            out.append(dict(pos=three(mi.Point3f, s["pos"]), axis=three(mi.Vector3f, s["axis"]), rgb=three(mi.Color3f, s["rgb"]),
                            cutoff=dr.opaque(mi.Float, cc),
                            power=three(mi.Color3f, np.asarray(s["rgb"], np.float64) * 2 * math.pi * (1 - cc))))
        kept = adapter.__dict__["_spot_values"] = (adapter.spots, out)
    return kept[1]


def emit(adapter, count, gen):
    """Sample emitted packets (total launched flux = emitted power, split over count packets)."""
    spots = adapter.spots
    has_scene = len(adapter.scene.emitters()) > 0
    if spots and has_scene:
        raise NotImplementedError("Mixed spot and scene emitters are not used by the qualified scenes")
    if has_scene:
        ray, weight, _ = adapter.scene.sample_emitter_ray(0., gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()),
                                                       mi.Point2f(gen.next_float32(), gen.next_float32()), mi.Bool(True))
        return Packets(ray.o, ray.d, mi.Color3f(weight) / count)
    n = len(spots)
    pick = mi.UInt32(dr.minimum(gen.next_float32() * n, n - 1))
    uv = mi.Point2f(gen.next_float32(), gen.next_float32())
    origin, direction, flux = mi.Point3f(0), mi.Vector3f(0, 0, 1), mi.Color3f(0)
    for j, s in enumerate(_spot_values(adapter)):
        on = dr.eq(pick, j)
        local = mi.warp.square_to_uniform_cone(uv, s["cutoff"])
        origin = dr.select(on, s["pos"], origin)
        direction = dr.select(on, mi.Frame3f(s["axis"]).to_world(local), direction)
        flux = dr.select(on, s["power"] * (n / count), flux)
    return Packets(origin, direction, flux)


def direct_light(adapter, si, gen, active, sample=None, density=False):
    """Next-event estimate of the radiance arriving at si from the sources, visibility included.

    Returns (world direction toward the source, value, active), where value multiplies f(w_cam, w_light) cos to give
    the direct scattered radiance: emitted radiance / solid-angle pdf for area emitters, I / d^2 times the light
    count for point lights (one light picked uniformly).
    sample: the two numbers in [0, 1) that pick the point on an area emitter (default: drawn from gen), so that a
    caller can stratify them over the samples of a pixel.
    density=True: a fourth value, the density per solid angle with which the direction was drawn (area emitters;
    0 for point lights, whose direction has no density).
    """
    spots = adapter.spots
    if spots:
        n = len(spots)
        pick = mi.UInt32(dr.minimum(gen.next_float32() * n, n - 1))
        w, dist, value, on = mi.Vector3f(0, 0, 1), mi.Float(0), mi.Color3f(0), mi.Bool(False)
        for j, s in enumerate(_spot_values(adapter)):
            v = s["pos"] - si.p
            d = dr.maximum(dr.norm(v), RAY_EPSILON)
            wj = v / d
            sel = dr.eq(pick, j)
            inside = dr.dot(-wj, s["axis"]) > s["cutoff"]
            w, dist = dr.select(sel, wj, w), dr.select(sel, d, dist)
            value = dr.select(sel, s["rgb"] * (n / (d * d)), value)
            on |= sel & inside
        active = active & on
        ray = mi.Ray3f(si.p + si.n * RAY_EPSILON * dr.sign(dr.dot(si.n, w)), w)
        ray.maxt = dist * (1 - 1e-4)
        active &= ~adapter.scene.ray_test(ray, active)
        return (w, dr.select(active, value, 0.), active) + ((mi.Float(0),) if density else ())
    if sample is None:
        sample = mi.Point2f(gen.next_float32(), gen.next_float32())
    ds, value = adapter.scene.sample_emitter_direction(si, sample, True, active)
    active = active & (ds.pdf > 0)
    return (ds.d, dr.select(active, mi.Color3f(value), 0.), active) + ((dr.select(active, ds.pdf, 0.),) if density else ())
