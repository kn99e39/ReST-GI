"""Physical reference operators for the WL139 Phase A representation diagnosis.

Reference-only code. It traces light-side flux packets through the fixtures' original physical materials
and media, and renders event-tagged camera references. CoFLO framework modules never import it.

Event counting follows WL101: every surface scattering, one complete medium excursion (entry to first exit)
and one ballistic medium crossing are one interaction each. Band n counts the interactions on the camera
path, emission excluded.
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

EPS = 1e-4


def to_torch3(v):
    return torch.stack([v.x.torch(), v.y.torch(), v.z.torch()], -1).to(torch.float64)


def to_torch_rgb(c):
    return torch.stack([c[0].torch(), c[1].torch(), c[2].torch()], -1).to(torch.float64)


def to_dr3(t, kind=mi.Vector3f):
    t = t.to(torch.float32).contiguous()
    return kind(mi.Float(t[:, 0].contiguous()), mi.Float(t[:, 1].contiguous()), mi.Float(t[:, 2].contiguous()))


def compact(mask):
    """Indices of true lanes, compacted in torch: Dr.Jit 0.4.6 stream compaction hangs on this RTX 5080
    above about 16k lanes."""
    mask = mi.Bool(mask)
    dr.eval(mask)
    index = torch.nonzero(mask.torch())[:, 0].to(torch.int32)
    return mi.UInt32(mi.Int32(index)) if len(index) else mi.UInt32()


def index_torch(u):
    return mi.Int32(u).torch().long() if dr.width(u) else torch.zeros(0, dtype=torch.long, device="cuda")


def rng(count, seed):
    v0, v1 = mi.sample_tea_32(dr.opaque(mi.UInt32, seed & 0xffffffff), dr.arange(mi.UInt32, count))
    return mi.PCG32(size=count, initstate=mi.UInt64(v0) | (mi.UInt64(v1) << 32), initseq=mi.UInt64(v1))


class Packets:
    """World-space flux packets in transit: origin, unit travel direction, RGB flux."""

    def __init__(self, origin, direction, flux):
        self.origin, self.direction, self.flux = origin, direction, flux


# ---------------------------------------------------------------------------------------------- sources
def emit(fixture, count, gen):
    """Sample emitted packets from every source (Mitsuba emitters and fixture spot lights)."""
    spots = fixture.spots
    has_scene = len(fixture.scene.emitters()) > 0
    if spots and has_scene:
        raise NotImplementedError("Mixed spot and scene emitters are not used by the fixtures")
    if has_scene:
        ray, weight, _ = fixture.scene.sample_emitter_ray(0., gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()),
                                                       mi.Point2f(gen.next_float32(), gen.next_float32()), mi.Bool(True))
        return Packets(ray.o, ray.d, mi.Color3f(weight) / count)
    n = len(spots)
    pick = mi.UInt32(dr.minimum(gen.next_float32() * n, n - 1))
    uv = mi.Point2f(gen.next_float32(), gen.next_float32())
    origin, direction, flux = mi.Point3f(0), mi.Vector3f(0, 0, 1), mi.Color3f(0)
    for j, s in enumerate(spots):
        on = dr.eq(pick, j)
        cc = max(float(s["cos_cutoff"]), -1.)          # scene86 marks point lights with cos_cut = -2
        local = mi.warp.square_to_uniform_cone(uv, cc)
        world = mi.Frame3f(mi.Vector3f(*map(float, s["axis"]))).to_world(local)
        power = np.asarray(s["rgb"], np.float64) * 2 * math.pi * (1 - cc) * n / count
        origin = dr.select(on, mi.Point3f(*map(float, s["pos"])), origin)
        direction = dr.select(on, world, direction)
        flux = dr.select(on, mi.Color3f(*map(float, power)), flux)
    return Packets(origin, direction, flux)


# ---------------------------------------------------------------------------------------------- medium domain
def medium_walk(fixture, p, d, gen, active):
    """Entry -> first exit through the fixture's homogeneous index-matched medium (isotropic phase).

    Returns (exit point, exit direction, weight, scattered). Ballistic exits keep the entry direction.
    """
    m = fixture.medium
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


# ---------------------------------------------------------------------------------------------- light tracing
class Incidence:
    """Incident packets at carrier surfaces for one order: surface index, hit point, direction to source, flux."""

    def __init__(self, surface, point, toward, flux):
        self.surface, self.point, self.toward, self.flux = surface, point, toward, flux

    def __len__(self):
        return len(self.surface)


def intersect(fixture, packets):
    """Couple packets to the next surface. Returns (si, spec index, valid)."""
    ray = mi.Ray3f(packets.origin, packets.direction)
    si = fixture.scene.ray_intersect(ray)
    valid = si.is_valid() & dr.eq(si.emitter(fixture.scene, si.is_valid()), None)
    index = fixture.shape_index(si)
    valid &= index < len(fixture.specs)
    return si, index, valid


def incidence(si, index, packets, valid):
    keep = compact(valid)
    g = lambda x: dr.gather(type(x), x, keep)
    front = g(dr.dot(si.n, -packets.direction) > 0)
    return Incidence(index_torch(g(index)), to_torch3(g(si.p)), to_torch3(g(-packets.direction)),
                     to_torch_rgb(g(packets.flux))), (front.torch().bool() if dr.width(front) else torch.zeros(0, dtype=torch.bool, device='cuda'))


def medium_spec_index(fixture):
    if fixture.medium is None:
        return None
    return next(i for i, s in enumerate(fixture.specs) if s.shape_id == fixture.medium["shape_id"])


class Departure:
    """Outgoing packets with the surface they leave: spec index and departure point."""

    def __init__(self, packets, surface, point):
        self.packets, self.surface, self.point = packets, surface, point


def scatter(fixture, si, index, packets, seed, valid):
    """Apply the physical intrinsic response at the hits (surface material or medium excursion).
    A fresh random stream of the packet width is drawn from seed."""
    gen = rng(dr.width(valid), seed)
    medium_index = medium_spec_index(fixture)
    in_medium = valid & (dr.eq(index, medium_index) if medium_index is not None else mi.Bool(False))
    surface = valid & ~in_medium
    response = fixture.bind(si, surface)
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
        p, w, b, _ = medium_walk(fixture, si.p, packets.direction, gen, in_medium)
        origin = dr.select(in_medium, p + w * EPS, origin)
        point = dr.select(in_medium, p, point)
        direction = dr.select(in_medium, w, direction)
        flux = dr.select(in_medium, packets.flux * b, flux)
        alive |= in_medium & (dr.max(b) > 0)
    alive &= dr.all(dr.isfinite(flux)) & (dr.max(flux) > 0)
    keep = compact(alive)
    g = lambda x: dr.gather(type(x), x, keep)
    return Departure(Packets(g(origin), g(direction), g(flux)), g(index), g(point))


def trace_light(fixture, count, depth, seed, on_incidence=None, on_departure=None, on_hit=None):
    """Physical light tracing. on_incidence(order, Incidence, front) receives e_order (order 1 = direct);
    on_departure(order, Departure) receives b_order, the response to e_order; on_hit(order, si, index,
    packets, valid) sees the raw Dr.Jit hits (used by the exact-state camera control)."""
    fixture.reseed(seed * 100003 + 1)
    gen = rng(count, seed)
    packets = emit(fixture, count, gen)
    launched = to_torch_rgb(packets.flux).sum(0)
    for order in range(1, depth + 1):
        if dr.width(packets.flux) == 0:
            break
        si, index, valid = intersect(fixture, packets)
        if on_incidence is not None:
            inc, front = incidence(si, index, packets, valid)
            on_incidence(order, inc, front)
        if on_hit is not None:
            on_hit(order, si, index, packets, valid)
        if order == depth and on_departure is None:
            break
        dep = scatter(fixture, si, index, packets, seed * 1000003 + order * 7919, valid)
        if on_departure is not None:
            on_departure(order, dep)
        packets = dep.packets
    return launched


def arrive(fixture, point, toward, flux):
    """Packets that arrive at given surface points from the given directions (decoded incident state)."""
    origin = point + toward * 2e-3
    return Packets(to_dr3(origin, mi.Point3f), to_dr3(-toward), to_dr3(flux, mi.Color3f))


def depart(point, direction, flux):
    return Packets(to_dr3(point + direction * EPS, mi.Point3f), to_dr3(direction), to_dr3(flux, mi.Color3f))


# ---------------------------------------------------------------------------------------------- exact-state camera control
class CameraSplat:
    """Reads incident packets with no representation: each surface incidence is connected to the pinhole camera
    (light tracing, t = 1). Pixel value = mean radiance over the pixel footprint on the image plane, as the
    camera renderers define it. Medium surfaces are skipped (their exits are not connectable)."""

    def __init__(self, fixture, depth):
        self.fixture, self.res = fixture, fixture.resolution
        o, f, r, u = fixture.pinhole()
        self.o, self.f = mi.Point3f(*map(float, o)), np.asarray(f)
        self.sx, self.sy = float(np.linalg.norm(r)), float(np.linalg.norm(u))
        self.r, self.u = r / self.sx, u / self.sy
        self.image = torch.zeros(depth + 1, self.res * self.res, 3, dtype=torch.float64, device='cuda')
        self.medium = medium_spec_index(fixture)
        self.apix = (2 * self.sx / self.res) * (2 * self.sy / self.res)

    def __call__(self, order, si, index, packets, valid):
        if order >= self.image.shape[0]:
            return
        fx = self.fixture
        active = mi.Bool(valid)
        if self.medium is not None:
            active &= dr.neq(index, self.medium)
        to_cam = self.o - si.p
        dist = dr.norm(to_cam)
        wc = to_cam / dist
        V = mi.Vector3f
        f, r, u = (V(*map(float, a)) for a in (self.f, self.r, self.u))
        cos_c = dr.dot(-wc, f)
        x = dr.dot(-wc, r) / dr.maximum(cos_c, 1e-12) / self.sx
        y = dr.dot(-wc, u) / dr.maximum(cos_c, 1e-12) / self.sy
        jj = dr.floor((x + 1) * .5 * self.res)
        ii = dr.floor((1 - y) * .5 * self.res)
        active &= (cos_c > 1e-6) & (jj >= 0) & (jj < self.res) & (ii >= 0) & (ii < self.res)
        wi, wo = si.to_local(-packets.direction), si.to_local(wc)
        active &= (wi.z > 1e-7) & (wo.z > 1e-7)
        ray = mi.Ray3f(si.p + si.n * 1e-4, wc)
        ray.maxt = dist * (1 - 1e-4)
        active &= ~fx.scene.ray_test(ray, active)
        response = fx.bind(si, active)
        value = response.eval(dr.select(active, wi, V(0, 0, 1)), dr.select(active, wo, V(0, 0, 1)), active, importance=True)
        contrib = packets.flux * value / (dist * dist * self.apix * cos_c * cos_c * cos_c)
        keep = compact(active & dr.all(dr.isfinite(contrib)))
        if dr.width(keep) == 0:
            return
        g = lambda z: dr.gather(type(z), z, keep)
        pix = (index_torch(mi.UInt32(g(ii))) * self.res + index_torch(mi.UInt32(g(jj)))).long()
        self.image[order].index_add_(0, pix, to_torch_rgb(g(contrib)).double())

    def bands(self, launches):
        return (self.image / launches).reshape(-1, self.res, self.res, 3).cpu().numpy()


# ---------------------------------------------------------------------------------------------- tagged camera reference
def tagged_camera(fixture, spp, seed, depth, batch=4):
    """Event-tagged next-event-estimation walk on the scene's Mitsuba BSDFs (no media).

    Same estimator family as walk130a.walk_pt86 (NEE at non-delta vertices, BSDF continuation, emitter
    hits terminate), with direct emitter visibility returned as band 0. Returns [depth + 1, res, res, 3].
    """
    if fixture.medium is not None or fixture.spots:
        raise NotImplementedError("Use the fixture's original renderer for spot-light or medium scenes")
    res = fixture.resolution
    n = res * res
    acc = np.zeros((depth + 1, n, 3), np.float64)
    ctx = mi.BSDFContext()
    done = 0
    while done < spp:
        b = min(batch, spp - done)
        fixture.reseed(seed * 100003 + done + 7)
        ray, pixel = fixture.rays(seed * 7919 + done, b)
        gen = rng(n * b, seed * 104729 + done + 1)
        thr, active = mi.Color3f(1.), mi.Bool(True)
        bands = [mi.Color3f(0.) for _ in range(depth + 1)]
        for k in range(depth + 1):
            si = fixture.scene.ray_intersect(ray, active)
            em = si.emitter(fixture.scene, active)
            if k == 0:
                bands[0] = dr.select(si.is_valid() & dr.neq(em, None), em.eval(si, si.is_valid()), 0.)
            active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
            if k == depth:
                break
            bsdf = si.bsdf(ray)
            act = active & ~mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            ds, emw = fixture.scene.sample_emitter_direction(si, mi.Point2f(gen.next_float32(), gen.next_float32()), True, act)
            wo = si.to_local(ds.d)
            act &= wo.z > 1e-6
            value = bsdf.eval(ctx, si, wo, act)
            bands[k + 1] = bands[k + 1] + dr.select(act & (ds.pdf > 0), thr * value * emw, 0.)
            bs, bw = bsdf.sample(ctx, si, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()), active)
            thr = thr * bw
            active &= dr.any(dr.neq(bw, 0.)) & (bs.wo.z > 1e-6)
            ray = si.spawn_ray(si.to_world(bs.wo))
            dr.eval(thr, active, ray, *bands)
        pix = index_torch(pixel).cpu().numpy()
        for k in range(depth + 1):
            img = np.stack([np.asarray(bands[k][c], np.float64) for c in range(3)], -1)
            np.add.at(acc[k], pix, img)
        done += b
    return (acc / spp).reshape(depth + 1, res, res, 3)
