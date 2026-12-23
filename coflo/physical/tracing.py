"""Physical light tracing over a scene adapter.

Event counting follows WL101: every surface scattering, one complete medium excursion (entry to first exit), one
ballistic medium crossing and one complete dielectric excursion (entry, or exterior reflection, to the exit through
the boundary) are one interaction each. Order k counts interactions on the light path: e_1 is
the direct incidence, b_k the response to e_k.

``scatter`` applies the scene's own physical response (surface BSDF, the homogeneous medium walk, or the dielectric
excursion with the scene's own dielectric BSDF). It is
reference-side computation (training targets, oracle diagnostics); production learned transport does not use it.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

from .emission import Packets, emit
from .interop import bool_torch, compact, gather_all, index_torch, rng, to_dr3, to_torch3, to_torch_rgb

EPS = 1e-4


class Incidence:
    """Incident packets at carrier surfaces for one order: spec index, hit point, direction to the source, flux.
    prim is the triangle index of each hit (used by mesh surfaces of the carrier)."""

    def __init__(self, surface, point, toward, flux, front, prim=None):
        self.surface, self.point, self.toward, self.flux, self.front = surface, point, toward, flux, front
        self.prim = prim

    def __len__(self):
        return len(self.surface)


class Departure:
    """Outgoing packets with the surface they leave: spec index and departure point (prim: triangle index)."""

    def __init__(self, packets, surface, point, prim=None):
        self.packets, self.surface, self.point, self.prim = packets, surface, point, prim


def sided(adapter):
    """True when the adapter's carrier has surfaces whose side is decided per hit: two-sided surfaces and meshes."""
    flag = getattr(adapter, "_sided", None)
    if flag is None:
        flag = any(getattr(s, "two_sided", False) or s.kind == "mesh" for s in adapter.specs)
        adapter._sided = flag
    return flag


def facing(adapter, si, index, direction):
    """Orient a hit to the side it is scattered on, by the rule of the scene's own materials: the side is the sign of
    the arrival direction in the shading frame. A two-sided surface hit on its back gets its shading frame flipped,
    so the code that follows sees every scattering hit as a front hit, and the geometric normal is turned to the
    same side. A scene without two-sided or mesh carrier surfaces is returned unchanged."""
    if not sided(adapter):
        return si
    table = getattr(adapter, "_two_sided", None)
    if table is None:
        flags = [bool(getattr(s, "two_sided", False)) for s in adapter.specs] + [False]
        table = adapter._two_sided = mi.UInt32(mi.Int32(torch.tensor(flags, dtype=torch.int32, device="cuda")))
    two = dr.neq(dr.gather(mi.UInt32, table, dr.minimum(index, len(adapter.specs)), si.is_valid()), 0)
    flip = si.is_valid() & two & (si.wi.z < 0)
    frame = si.sh_frame
    si.sh_frame = mi.Frame3f(frame.s, dr.select(flip, -frame.t, frame.t), dr.select(flip, -frame.n, frame.n))
    si.wi = mi.Vector3f(si.wi.x, dr.select(flip, -si.wi.y, si.wi.y), dr.select(flip, -si.wi.z, si.wi.z))
    si.n = dr.select((si.wi.z > 0) & (dr.dot(si.n, direction) > 0), -si.n, si.n)
    return si


def intersect(adapter, packets):
    """Couple packets to the next surface. Returns (si, spec index, valid); emitters and non-carrier shapes absorb."""
    si = adapter.scene.ray_intersect(mi.Ray3f(packets.origin, packets.direction))
    valid = si.is_valid() & dr.eq(si.emitter(adapter.scene, si.is_valid()), None)
    index = adapter.shape_index(si)
    valid &= index < len(adapter.specs)
    si = facing(adapter, si, index, packets.direction)
    return si, index, valid


def incidence(si, index, packets, valid):
    keep = compact(valid)
    front, idx, p, d, flux = gather_all(keep, dr.dot(si.n, -packets.direction) > 0, index, si.p, -packets.direction, packets.flux)
    prim = index_torch(dr.gather(mi.UInt32, si.prim_index, keep))
    return Incidence(index_torch(idx), to_torch3(p), to_torch3(d), to_torch_rgb(flux), bool_torch(front), prim)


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


def dielectric_spec_index(adapter):
    d = getattr(adapter, "dielectric", None)
    if d is None:
        return None
    return next(i for i, s in enumerate(adapter.specs) if s.shape_id == d["shape_id"])


def dielectric_walk(adapter, si, d, gen, active, mode=None):
    """Physical excursion through a closed dielectric object with its own BSDF: sample at the entry hit; a reflected
    sample leaves at once, a transmitted one is traced inside, sampled at every interior hit, until a sample leaves
    through the boundary. Returns (exit point, exit direction, weight, valid). Light-side (importance) by default."""
    ctx = mi.BSDFContext(mode if mode is not None else mi.TransportMode.Importance)
    cur, w = mi.SurfaceInteraction3f(si), mi.Vector3f(d)
    beta, alive = mi.Color3f(1.), mi.Bool(active)
    out_p, out_w, out_b, done = mi.Point3f(si.p), mi.Vector3f(d), mi.Color3f(0.), mi.Bool(False)
    for _ in range(adapter.dielectric.get("max_internal", 32)):
        bsdf = cur.bsdf()
        cur.wi = cur.to_local(-w)
        bs, weight = bsdf.sample(ctx, cur, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()), alive)
        wn = cur.to_world(bs.wo)
        ok = alive & (dr.max(weight) > 0) & dr.all(dr.isfinite(weight))
        beta = dr.select(ok, beta * weight, beta)
        leave = ok & (dr.dot(wn, cur.n) > 0)
        out_p = dr.select(leave, cur.p, out_p)
        out_w = dr.select(leave, wn, out_w)
        out_b = dr.select(leave, beta, out_b)
        done |= leave
        alive = ok & ~leave
        nxt = adapter.scene.ray_intersect(cur.spawn_ray(wn), alive)
        alive &= nxt.is_valid()
        cur = nxt                                   # lanes that are not alive are masked from here on
        w = dr.select(alive, wn, w)
        dr.eval(cur, w, beta, alive, out_p, out_w, out_b, done)
    return out_p, out_w, out_b, done


def scatter(adapter, si, index, packets, seed, valid):
    """Apply the physical response at the hits (surface material or medium excursion). A fresh random stream of
    the packet width is drawn from seed."""
    gen = rng(dr.width(valid), seed)
    medium_index = medium_spec_index(adapter)
    in_medium = valid & (dr.eq(index, medium_index) if medium_index is not None else mi.Bool(False))
    diel_index = dielectric_spec_index(adapter)
    in_diel = valid & (dr.eq(index, diel_index) if diel_index is not None else mi.Bool(False))
    surface = valid & ~in_medium & ~in_diel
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
    if diel_index is not None:
        p, w, b, ok_d = dielectric_walk(adapter, si, packets.direction, gen, in_diel)
        origin = dr.select(in_diel, p + w * EPS, origin)
        point = dr.select(in_diel, p, point)
        direction = dr.select(in_diel, w, direction)
        flux = dr.select(in_diel, packets.flux * b, flux)
        alive |= in_diel & ok_d
    alive &= dr.all(dr.isfinite(flux)) & (dr.max(flux) > 0)
    keep = compact(alive)
    o, d, f, idx, pt = gather_all(keep, origin, direction, flux, index, point)
    return Departure(Packets(o, d, f), idx, pt, dr.gather(mi.UInt32, si.prim_index, keep))


def trace_light(adapter, count, depth, seed, on_incidence=None, on_departure=None, on_hit=None, allow=None):
    """Physical light tracing. on_incidence(order, Incidence) receives e_order (order 1 = direct); on_departure(order,
    Departure) receives b_order, the response to e_order; on_hit(order, si, index, packets, valid) sees raw hits.
    allow(order, si, index) -> mask of hits whose interaction is allowed at that order (others absorb): the physical
    counterpart of sequence-resolved responses. Returns the launched RGB flux."""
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
        allowed = valid if allow is None else valid & allow(order, si, index)
        dep = scatter(adapter, si, index, packets, seed * 1000003 + order * 7919, allowed)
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
