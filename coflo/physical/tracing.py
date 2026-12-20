"""Physical light tracing over a scene adapter.

Event counting follows WL101: every surface scattering, one complete medium excursion (entry to first exit) and
one ballistic medium crossing are one interaction each. Order k counts interactions on the light path: e_1 is
the direct incidence, b_k the response to e_k.

``scatter`` applies the scene's own physical response (surface BSDF or the homogeneous medium walk). It is
reference-side computation (training targets, oracle diagnostics); production learned transport does not use it.
"""

import math

import drjit as dr
import mitsuba as mi

from .emission import Packets, emit
from .interop import bool_torch, compact, gather_all, index_torch, rng, to_dr3, to_torch3, to_torch_rgb

EPS = 1e-4


class Incidence:
    """Incident packets at carrier surfaces for one order: spec index, hit point, direction to the source, flux."""

    def __init__(self, surface, point, toward, flux, front):
        self.surface, self.point, self.toward, self.flux, self.front = surface, point, toward, flux, front

    def __len__(self):
        return len(self.surface)


class Departure:
    """Outgoing packets with the surface they leave: spec index and departure point."""

    def __init__(self, packets, surface, point):
        self.packets, self.surface, self.point = packets, surface, point


def intersect(adapter, packets):
    """Couple packets to the next surface. Returns (si, spec index, valid); emitters and non-carrier shapes absorb."""
    si = adapter.scene.ray_intersect(mi.Ray3f(packets.origin, packets.direction))
    valid = si.is_valid() & dr.eq(si.emitter(adapter.scene, si.is_valid()), None)
    index = adapter.shape_index(si)
    valid &= index < len(adapter.specs)
    return si, index, valid


def incidence(si, index, packets, valid):
    keep = compact(valid)
    front, idx, p, d, flux = gather_all(keep, dr.dot(si.n, -packets.direction) > 0, index, si.p, -packets.direction, packets.flux)
    return Incidence(index_torch(idx), to_torch3(p), to_torch3(d), to_torch_rgb(flux), bool_torch(front))


def medium_spec_index(adapter):
    if adapter.medium is None:
        return None
    return next(i for i, s in enumerate(adapter.specs) if s.shape_id == adapter.medium["shape_id"])


def medium_walk(adapter, p, d, gen, active):
    """Physical entry -> first exit walk through the homogeneous index-matched medium (isotropic phase).

    Returns (exit point, exit direction, weight, scattered). Ballistic exits keep the entry direction.
    """
    m = adapter.medium
    centre, radius, sigma = mi.Point3f(*m["center"]), m["radius"], m["sigma"]
    albedo = mi.Color3f(*m["albedo"])
    pos, w = mi.Point3f(p + d * 1e-6), mi.Vector3f(d)
    beta, alive = mi.Color3f(1.), mi.Bool(active)
    out_p, out_w, out_b = mi.Point3f(p), mi.Vector3f(d), mi.Color3f(0.)
    scattered = mi.Bool(False)
    for _ in range(m["max_collisions"]):
        q = pos - centre
        b = dr.dot(q, w)
        end = dr.maximum(-b + dr.sqrt(dr.maximum(b * b + radius * radius - dr.squared_norm(q), 0.)), 0.)
        distance = -dr.log(dr.maximum(1. - gen.next_float32(), 1e-12)) / sigma
        collide = alive & (distance < end)
        leave = alive & ~collide
        out_p = dr.select(leave, pos + w * end, out_p)
        out_w = dr.select(leave, w, out_w)
        out_b = dr.select(leave, beta, out_b)
        pos = dr.select(collide, pos + w * distance, pos)
        beta = dr.select(collide, beta * albedo, beta)
        scattered |= collide
        u, v = gen.next_float32(), gen.next_float32()
        z = 1 - 2 * u
        r = dr.sqrt(dr.maximum(1 - z * z, 0.))
        w = dr.select(collide, mi.Vector3f(r * dr.cos(2 * math.pi * v), r * dr.sin(2 * math.pi * v), z), w)
        alive = collide
        dr.eval(pos, w, beta, alive, out_p, out_w, out_b, scattered)
    return out_p, out_w, out_b, scattered


def scatter(adapter, si, index, packets, seed, valid):
    """Apply the physical response at the hits (surface material or medium excursion). A fresh random stream of
    the packet width is drawn from seed."""
    gen = rng(dr.width(valid), seed)
    medium_index = medium_spec_index(adapter)
    in_medium = valid & (dr.eq(index, medium_index) if medium_index is not None else mi.Bool(False))
    surface = valid & ~in_medium
    response = adapter.bind(si, surface)
    wi = si.to_local(-packets.direction)
    surface &= wi.z > 1e-7
    u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
    wo, _, weight, ok = response.sample(dr.select(surface, wi, mi.Vector3f(0, 0, 1)), u1, u2, surface, importance=True)
    ok &= surface
    direction = si.to_world(wo)
    origin = si.spawn_ray(direction).o
    point = mi.Point3f(si.p)
    flux = packets.flux * dr.select(ok, weight, 0.)
    alive = mi.Bool(ok)
    if medium_index is not None:
        p, w, b, _ = medium_walk(adapter, si.p, packets.direction, gen, in_medium)
        origin = dr.select(in_medium, p + w * EPS, origin)
        point = dr.select(in_medium, p, point)
        direction = dr.select(in_medium, w, direction)
        flux = dr.select(in_medium, packets.flux * b, flux)
        alive |= in_medium & (dr.max(b) > 0)
    alive &= dr.all(dr.isfinite(flux)) & (dr.max(flux) > 0)
    o, d, f, idx, pt = gather_all(compact(alive), origin, direction, flux, index, point)
    return Departure(Packets(o, d, f), idx, pt)


def trace_light(adapter, count, depth, seed, on_incidence=None, on_departure=None, on_hit=None):
    """Physical light tracing. on_incidence(order, Incidence) receives e_order (order 1 = direct); on_departure(order,
    Departure) receives b_order, the response to e_order; on_hit(order, si, index, packets, valid) sees raw hits.
    Returns the launched RGB flux."""
    adapter.reseed(seed * 100003 + 1)
    gen = rng(count, seed)
    packets = emit(adapter, count, gen)
    launched = to_torch_rgb(packets.flux).sum(0)
    for order in range(1, depth + 1):
        if dr.width(packets.flux) == 0:
            break
        si, index, valid = intersect(adapter, packets)
        if on_incidence is not None:
            on_incidence(order, incidence(si, index, packets, valid))
        if on_hit is not None:
            on_hit(order, si, index, packets, valid)
        if order == depth and on_departure is None:
            break
        dep = scatter(adapter, si, index, packets, seed * 1000003 + order * 7919, valid)
        if on_departure is not None:
            on_departure(order, dep)
        packets = dep.packets
    return launched


def depart(point, direction, flux):
    """Packets leaving surface points (decoded outgoing state)."""
    return Packets(to_dr3(point + direction * EPS, mi.Point3f), to_dr3(direction), to_dr3(flux, mi.Color3f))


def arrive(point, toward, flux):
    """Packets arriving at surface points from the given directions (decoded incident state)."""
    return Packets(to_dr3(point + toward * 2e-3, mi.Point3f), to_dr3(-toward), to_dr3(flux, mi.Color3f))
