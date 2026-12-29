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


def medium_walk(adapter, p, d, gen, active, ledger=None):
    """Physical entry -> first exit walk through the homogeneous index-matched medium (isotropic phase).

    Returns (exit point, exit direction, weight, scattered). Ballistic exits keep the entry direction. A medium
    described by its boundary surface (``boundary``: a scene holding that closed surface alone) is walked by ray
    queries, whatever its shape; ``center`` and ``radius`` describe a sphere."""
    m = adapter.medium
    if "boundary" in m:                             # ledger["prim"]: the triangle each packet leaves through
        return medium_walk_surface(m, p, d, gen, active, ledger)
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


class MediumObjects:
    """What the shapes of a scene do to a packet inside the medium bounded by one of them: a table by shape, so that a
    collision step holds no call into the materials. Untextured diffuse reflectances only."""

    def __init__(self, scene, shell):
        """shell: shape id of the medium's boundary."""
        import numpy as np
        rows = {}
        for shape in scene.shapes():
            bsdf = shape.bsdf()
            rgb, both = np.zeros(3), False
            if shape.id() != shell and not shape.is_emitter():
                names = [k for k in mi.traverse(bsdf).keys() if k.endswith("reflectance.value")]
                if not int(bsdf.flags()) & int(mi.BSDFFlags.Transmission):
                    if len(names) != 1 or "SmoothDiffuse" not in str(bsdf):
                        raise NotImplementedError(f"{shape.id()}: only untextured diffuse objects may stand in a medium")
                    rgb = np.array(mi.traverse(bsdf)[names[0]], np.float64).reshape(-1)[:3]
                    both = bool(int(bsdf.flags()) & int(mi.BSDFFlags.BackSide))
            rows[int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(shape))[0])] = (shape.id() != shell, both, *rgb)
        table = np.zeros((max(rows) + 1, 5), np.float32)
        for k, row in rows.items():
            table[k] = row
        self.foreign, self.both, *rgb = (mi.Float(table[:, k].copy()) for k in range(5))
        self.rgb = mi.Color3f(*rgb)
        dr.eval(self.foreign, self.both, self.rgb)

    def reflectance(self, si, back):
        """(hits on an object other than the boundary, RGB reflectance on the side that was hit)."""
        k = dr.reinterpret_array_v(mi.UInt32, si.shape)
        ok = si.is_valid()
        lit = ~back | (dr.gather(mi.Float, self.both, k, ok) > .5)
        return dr.gather(mi.Float, self.foreign, k, ok) > .5, dr.select(lit, dr.gather(mi.Color3f, self.rgb, k, ok), 0.)


def light_sample(scene, p, gen, active):
    """Direction, distance and emitted radiance / solid-angle pdf of one emitter sample from p, visibility not tested."""
    ref = dr.zeros(mi.SurfaceInteraction3f, dr.width(p))
    ref.p, ref.t = p, 0.
    ds, value = scene.sample_emitter_direction(ref, mi.Point2f(gen.next_float32(), gen.next_float32()), False, active)
    return ds.d, ds.dist, mi.Color3f(value), active & (ds.pdf > 0)


def medium_walk_surface(medium, p, d, gen, active, ledger=None):
    """medium_walk for any closed surface: the distance to the exit is a ray query against medium["boundary"], a
    Mitsuba scene that holds the boundary alone (other objects inside or touching it are not seen), or, with
    medium["objects"] (a MediumObjects of that scene), a scene that also holds objects standing in the medium. Those
    scatter inside the excursion with their diffuse reflectance on the side their material scatters on, and absorb on
    the other side.

    sigma may be one number or one per channel. With one per channel the free flight is drawn for a channel picked in
    proportion to the packet's weights and weighted by the balance heuristic, which keeps the sum of the weights through
    every flight (a uniform pick lets their product grow without bound). ledger: optional dict that receives, per channel
    and as shares of the active lanes, ``truncated`` (weight still inside after max_collisions) and ``lost`` (rays that
    found no boundary or met it from outside: a surface that is not closed, or an origin off it).
    ledger["prim"] receives the triangle index of each exit; ledger = {"measure": False} asks for that alone.
    medium["offset"] (default EPS) is the step off the boundary at entry and exit; parts closer together than it are
    jumped.
    ledger["light"] = True asks for ledger["direct"]: per entry the radiance (Radiance-mode weight times emission) of
    the exits that reach an emitter after at least one event inside, estimated by one connection from every event
    straight out through the boundary. It stands for the scattered exits that would meet the emitter by chance, which
    the caller then leaves out. The boundary scene must hold the emitters and everything that can block them."""
    scene, albedo = medium["boundary"], mi.Color3f(*[float(a) for a in medium["albedo"]])
    sigma = [float(s) for s in medium["sigma"]] if isinstance(medium["sigma"], (list, tuple)) else [float(medium["sigma"])]
    chromatic, objects = len(set(sigma)) > 1, medium.get("objects")
    sig = mi.Color3f(*(sigma if len(sigma) == 3 else sigma * 3))
    n = max(dr.width(p), dr.width(d), dr.width(active))
    full = lambda x: dr.gather(type(x), x, dr.arange(mi.UInt32, n)) if dr.width(x) == n else x + dr.zeros(type(x), n)
    out_p, out_w, out_b = full(mi.Point3f(p)), full(mi.Vector3f(d)), dr.zeros(mi.Color3f, n)
    scattered, lost = dr.full(mi.Bool, False, n), dr.zeros(mi.Color3f, n)
    active = mi.Bool(active) & dr.full(mi.Bool, True, n)
    # one word per lane of the caller's stream seeds the lane's own stream, which then follows the lane
    s0, s1 = gen.next_uint32(), gen.next_uint32()
    # the boundary is a scene of its own: one kernel cannot hold ray queries of two scenes (Dr.Jit then drops the query
    # with only a warning), so everything that came from the caller's scene is evaluated first
    out_prim = dr.zeros(mi.UInt32, n)
    connect, direct = bool(ledger) and ledger.get("light", False), dr.zeros(mi.Color3f, n)
    dr.eval(direct)
    dr.eval(out_p, out_w, out_b, out_prim, scattered, lost, active, s0, s1)
    lane = compact(active)                          # caller's lanes still inside; the walk runs on these alone
    count = dr.width(lane)
    if count:
        pos, w, s0, s1 = gather_all(lane, out_p + out_w * medium.get("offset", EPS), out_w, s0, s1)
        gen = mi.PCG32(size=count, initstate=mi.UInt64(s0) | (mi.UInt64(s1) << 32), initseq=mi.UInt64(lane))
        beta, alive, hit = dr.full(mi.Color3f, 1., count), dr.full(mi.Bool, True, count), dr.full(mi.Bool, False, count)
        dr.eval(pos, w, beta, alive, hit, gen)
    for step in range(medium["max_collisions"]):
        if not dr.width(lane):
            break
        si = scene.ray_intersect(mi.Ray3f(pos, w), alive)
        inside = si.is_valid() & (dr.dot(si.n, w) > 0)
        met = mi.Bool(False)
        if objects is not None:                       # an object in the medium: reached unless the packet collides first
            back = dr.dot(si.n, w) > 0
            foreign, on_object = objects.reflectance(si, back)
            met = alive & si.is_valid() & foreign
            normal = dr.select(back, -si.n, si.n)
            inside |= met
        dr.scatter(lost, beta, lane, alive & ~inside)
        alive &= inside
        free = -dr.log(dr.maximum(1. - gen.next_float32(), 1e-12))
        if chromatic:
            total = dr.maximum(dr.sum(beta), 1e-30)
            chance = beta / total
            u = gen.next_float32()
            distance = free / dr.select(u < chance.x, sig.x, dr.select(u < chance.x + chance.y, sig.y, sig.z))
            pass_through = dr.exp(-sig * dr.minimum(distance, si.t))
            density = sig * pass_through
            at_exit = pass_through / dr.maximum(dr.sum(chance * pass_through), 1e-30)
            at_event = density / dr.maximum(dr.sum(chance * density), 1e-30)
        else:
            distance = free / sig.x
            at_exit, at_event = mi.Color3f(1.), mi.Color3f(1.)
        collide = alive & (distance < si.t)
        met &= alive & ~collide
        leave = alive & ~collide & ~met
        dr.scatter(out_p, si.p, lane, leave)
        dr.scatter(out_w, w, lane, leave)
        dr.scatter(out_b, beta * at_exit, lane, leave)
        dr.scatter(scattered, hit, lane, leave)
        dr.scatter(out_prim, si.prim_index, lane, leave)
        pos = dr.select(collide, pos + w * distance, pos)
        beta = dr.select(collide, beta * at_event * albedo, beta)
        hit |= collide | met
        u, v = gen.next_float32(), gen.next_float32()
        z = 1 - 2 * u
        r = dr.sqrt(dr.maximum(1 - z * z, 0.))
        w = dr.select(collide, mi.Vector3f(r * dr.cos(2 * math.pi * v), r * dr.sin(2 * math.pi * v), z), w)
        alive = collide
        if objects is not None:
            pos = dr.select(met, si.p + normal * medium.get("offset", EPS), pos)
            beta = dr.select(met, beta * at_exit * on_object, beta)
            w = dr.select(met, mi.Frame3f(normal).to_world(mi.warp.square_to_cosine_hemisphere(mi.Point2f(u, v))), w)
            alive |= met & (dr.max(beta) > 0)
        if connect:
            on = mi.Bool(alive)
            wl, far, light, on = light_sample(scene, pos, gen, on)
            phase = mi.Float(.25 / math.pi)
            if objects is not None:
                phase = dr.select(met, dr.maximum(dr.dot(wl, normal), 0.) / math.pi, phase)
                on &= phase > 0
            out = scene.ray_intersect(mi.Ray3f(pos, wl), on)
            on &= out.is_valid() & (dr.dot(out.n, wl) > 0) & (out.t < far)
            if objects is not None:
                on &= ~objects.reflectance(out, dr.dot(out.n, wl) > 0)[0]
            step_off = medium.get("offset", EPS)
            on &= ~scene.ray_test(mi.Ray3f(out.p + wl * step_off, wl, (far - out.t - step_off) * (1 - 1e-3), 0., mi.Color0f()), on)
            # lanes are unique, so gather + scatter adds; scatter_reduce in a ray-tracing kernel ran twice (Dr.Jit 0.4.6)
            total = dr.gather(mi.Color3f, direct, lane) + dr.select(on, beta * dr.exp(-sig * out.t) * light * phase, 0.)
            dr.eval(total)
            dr.scatter(direct, total, lane)
            dr.eval(direct)
        dr.eval(pos, w, beta, alive, hit, gen, out_p, out_w, out_b, out_prim, scattered, lost)
        if step < 4 or step % 4 == 3:
            keep = compact(alive)
            if dr.width(keep) < .8 * dr.width(lane):
                state, inc = gather_all(keep, gen.state, gen.inc)
                pos, w, beta, hit, lane = gather_all(keep, pos, w, beta, hit, lane)
                gen = mi.PCG32(size=max(dr.width(keep), 1))
                gen.state, gen.inc = state, inc
                alive = dr.full(mi.Bool, True, dr.width(keep))
                dr.eval(pos, w, beta, hit, lane, alive, gen)
    if ledger is not None:
        ledger["prim"], ledger["direct"] = out_prim, direct
    if ledger is not None and ledger.get("measure", True):
        entered = max(int(dr.count(active)[0]) if hasattr(dr.count(active), "__len__") else int(dr.count(active)), 1)
        share = lambda c: (to_torch_rgb(c).sum(0) / entered).tolist()
        ledger.update(lost=share(lost), truncated=share(dr.select(alive, beta, 0.)) if dr.width(lane) else [0.] * 3)
    return out_p, out_w, out_b, scattered


def dielectric_spec_index(adapter):
    d = getattr(adapter, "dielectric", None)
    if d is None:
        return None
    return next(i for i, s in enumerate(adapter.specs) if s.shape_id == d["shape_id"])


def dielectric_specs(adapter):
    """Spec indices of the adapter's dielectric objects: ``dielectrics`` (a list of descriptions) where the adapter has
    several, else the one of ``dielectric``."""
    many = getattr(adapter, "dielectrics", None)
    if many is None:
        one = dielectric_spec_index(adapter)
        return [] if one is None else [one]
    ids = [s.shape_id for s in adapter.specs]
    return [ids.index(d["shape_id"]) for d in many]


def among(index, specs):
    """Mask of the hits whose spec index is one of specs."""
    out = mi.Bool(False)
    for s in specs:
        out |= dr.eq(index, s)
    return out


def absorption(adapter, index):
    """RGB absorption coefficient inside the dielectric object of each hit, or None when no object absorbs."""
    many = getattr(adapter, "dielectrics", None)
    if not many or not any(max(d.get("sigma_a", (0.,))) > 0 for d in many):
        return None
    out = mi.Color3f(0.)
    for s, d in zip(dielectric_specs(adapter), many):
        out = dr.select(dr.eq(index, s), mi.Color3f(*[float(v) for v in d.get("sigma_a", (0., 0., 0.))]), out)
    return out


EARLY_EXIT = True                       # dielectric_walk stops at the round after which no lane is inside
COMPACT_BELOW = .5                      # ... and walks the active lanes alone when they are less than this share
RECORD_WALK = True                      # ... and records its rounds as one loop, one kernel in place of one a round (same numbers, same exits)


def dielectric_walk(adapter, si, d, gen, active, mode=None, index=None, ledger=None):
    """Physical excursion through a closed dielectric object with its own BSDF: sample at the entry hit; a reflected
    sample leaves at once, a transmitted one is traced inside, sampled at every interior hit, until a sample leaves
    through the boundary. Returns (exit point, exit direction, weight, valid). Light-side (importance) by default.
    index: spec index of the hits, needed where the adapter's dielectrics absorb. ledger: optional dict that receives
    ``prim``, the triangle index of each exit; ledger["light"] = True asks for ``direct``, the radiance of the exits
    that reach an emitter, by one connection from every interaction with the boundary (rough objects only: the caller
    then leaves the exits that meet an emitter by chance out)."""
    connect = bool(ledger) and ledger.get("light", False)
    many = getattr(adapter, "dielectrics", None)
    rounds = (many[0] if many else adapter.dielectric).get("max_internal", 32)
    width = dr.width(si.t)
    keep = None
    if COMPACT_BELOW and width > 1 and dr.width(gen.state) == width:
        if dr.width(d) != width:                        # one direction for all lanes
            d = mi.Vector3f(d) + dr.zeros(mi.Vector3f, width)
        if index is not None and dr.width(index) != width:
            index = mi.UInt32(index) + dr.zeros(mi.UInt32, width)
        dr.schedule(si, d, gen.state, gen.inc, *(() if index is None else (index,)))   # read below, with the mask
        keep = compact(mi.Bool(active) & dr.full(mi.Bool, True, width))
    if keep is not None and dr.width(keep) < COMPACT_BELOW * width:
        # The rounds below are kernels over every lane given, whatever share of them is inside an object. Walk the
        # active lanes alone (each with its own random stream, so with the same numbers) and put the exits back;
        # the caller's stream ends where all rounds would have left it.
        out_p, out_w = mi.Point3f(si.p), mi.Vector3f(d)
        out_b, done = dr.zeros(mi.Color3f, width), dr.zeros(mi.Bool, width)
        prim, direct = mi.UInt32(si.prim_index), dr.zeros(mi.Color3f, width)
        if dr.width(keep):
            part = mi.PCG32(size=dr.width(keep))
            part.state, part.inc = dr.gather(mi.UInt64, gen.state, keep), dr.gather(mi.UInt64, gen.inc, keep)
            inner = dict(light=True) if connect else {}
            p, w, b, ok = _dielectric_rounds(adapter, dr.gather(mi.SurfaceInteraction3f, si, keep), dr.gather(mi.Vector3f, d, keep),
                                             part, dr.full(mi.Bool, True, dr.width(keep)), mode,
                                             None if index is None else dr.gather(mi.UInt32, index, keep), inner, rounds)
            for whole, piece in ((out_p, p), (out_w, w), (out_b, b), (done, ok), (prim, inner["prim"])) + (((direct, inner["direct"]),) if connect else ()):
                dr.scatter(whole, piece, keep)
        gen += dr.opaque(mi.Int64, (5 if connect else 3) * rounds)
        if ledger is not None:
            ledger["prim"], ledger["direct"] = prim, direct
        return out_p, out_w, out_b, done
    return _dielectric_rounds(adapter, si, d, gen, active, mode, index, ledger, rounds)


def _dielectric_rounds(adapter, si, d, gen, active, mode, index, ledger, rounds):
    connect = bool(ledger) and ledger.get("light", False)
    scene, ctx = adapter.scene, mi.BSDFContext(mode if mode is not None else mi.TransportMode.Importance)
    many = getattr(adapter, "dielectrics", None)
    sigma_a = None if index is None else absorption(adapter, index)
    draws, start = 5 if connect else 3, mi.UInt64(gen.state)
    w, beta, alive, direct = mi.Vector3f(d), mi.Color3f(1.), mi.Bool(active), mi.Color3f(0.)
    out_p, out_w, out_b, done = mi.Point3f(si.p), mi.Vector3f(d), mi.Color3f(0.), mi.Bool(False)
    out_prim = mi.UInt32(si.prim_index)

    def event(cur):
        """One interaction with the boundary at cur; returns the ray of the lanes that stay inside."""
        nonlocal w, beta, alive, direct, out_p, out_w, out_b, done, out_prim
        bsdf = cur.bsdf()
        cur.wi = cur.to_local(-w)
        bs, weight = bsdf.sample(ctx, cur, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()), alive)
        wn = cur.to_world(bs.wo)
        if connect:
            wl, far, light, on = light_sample(scene, cur.p, gen, alive)
            on &= dr.dot(wl, cur.n) > 0
            f = bsdf.eval(ctx, cur, cur.to_local(wl), on)
            on &= dr.all(dr.isfinite(f)) & (dr.max(f) > 0)
            on &= ~scene.ray_test(cur.spawn_ray_to(cur.p + wl * far), on)
            direct = dr.select(on, direct + beta * f * light, direct)
        ok = alive & (dr.max(weight) > 0) & dr.all(dr.isfinite(weight))
        beta = dr.select(ok, beta * weight, beta)
        leave = ok & (dr.dot(wn, cur.n) > 0)
        out_p = dr.select(leave, cur.p, out_p)
        out_w = dr.select(leave, wn, out_w)
        out_prim = dr.select(leave, cur.prim_index, out_prim)
        out_b = dr.select(leave, beta, out_b)
        done = done | leave
        alive = ok & ~leave
        w = dr.select(alive, wn, w)
        return cur.spawn_ray(wn)

    def inside(ray):
        """Where the lanes that stay inside meet the boundary again."""
        nonlocal alive, beta
        nxt = scene.ray_intersect(ray, alive)
        alive = alive & nxt.is_valid()
        if many is not None:                        # another object inside or against this one is not its boundary
            alive = alive & dr.eq(dr.reinterpret_array_v(mi.UInt32, nxt.shape), own)
        if sigma_a is not None:
            beta = dr.select(alive, beta * dr.exp(-sigma_a * nxt.t), beta)
        return nxt                                  # lanes that are not alive are masked from here on

    own = dr.reinterpret_array_v(mi.UInt32, si.shape)
    if RECORD_WALK and rounds > 1 and dr.flag(dr.JitFlag.LoopRecord):
        ray = event(mi.SurfaceInteraction3f(si))
        width = max(dr.width(x) for x in (alive, ray.o, gen.state))
        wide = lambda x: type(x)(*[c + dr.zeros(mi.Float, width) for c in x])   # the loop wants all its variables in one width
        o, v, step = wide(mi.Point3f(ray.o)), wide(mi.Vector3f(ray.d)), dr.zeros(mi.UInt32, width)
        w, beta, direct, out_p, out_w, out_b = (wide(x) for x in (w, beta, direct, out_p, out_w, out_b))
        out_prim, alive, done = out_prim + step, alive & dr.full(mi.Bool, True, width), done & dr.full(mi.Bool, True, width)
        dr.eval(o, v, step, w, beta, direct, out_p, out_w, out_b, out_prim, alive, done, gen.state, own, *(() if sigma_a is None else (sigma_a,)))
        state = lambda: (o, v, step, w, beta, alive, out_p, out_w, out_b, out_prim, done, gen.state) + ((direct,) if connect else ())
        loop = mi.Loop("walk through a dielectric", state)
        while loop(alive & (step + 1 < rounds)):
            ray = event(inside(mi.Ray3f(o, v)))
            o, v, step = mi.Point3f(ray.o), mi.Vector3f(ray.d), step + 1
    else:
        cur = mi.SurfaceInteraction3f(si)
        for step in range(rounds):
            cur = inside(event(cur))
            dr.eval(cur, w, beta, alive, out_p, out_w, out_b, out_prim, done, direct, gen.state)
            # every round is a kernel of its own, whatever is still inside: stop when nothing is
            if EARLY_EXIT and step + 1 < rounds and not dr.any(alive):
                break
    # leave the random stream where all rounds would have left it, whatever their number (opaque: one kernel for any count)
    gen.state = start
    gen += dr.opaque(mi.Int64, draws * rounds)
    if ledger is not None:
        ledger["prim"], ledger["direct"] = out_prim, direct
    return out_p, out_w, out_b, done


def scatter(adapter, si, index, packets, seed, valid):
    """Apply the physical response at the hits (surface material or medium excursion). A fresh random stream of
    the packet width is drawn from seed."""
    gen = rng(dr.width(valid), seed)
    medium_index = medium_spec_index(adapter)
    in_medium = valid & (dr.eq(index, medium_index) if medium_index is not None else mi.Bool(False))
    diel = dielectric_specs(adapter)
    in_diel = valid & among(index, diel)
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
    alive, prim = mi.Bool(ok), mi.UInt32(si.prim_index)
    if medium_index is not None:
        p, w, b, _ = medium_walk(adapter, si.p, packets.direction, gen, in_medium, exits := {"measure": False})
        origin = dr.select(in_medium, p + w * adapter.medium.get("offset", EPS), origin)
        point = dr.select(in_medium, p, point)
        direction = dr.select(in_medium, w, direction)
        flux = dr.select(in_medium, packets.flux * b, flux)
        alive |= in_medium & (dr.max(b) > 0)
        prim = dr.select(in_medium, exits.get("prim", prim), prim)      # the triangle it leaves through, not the entry's
    if diel:
        p, w, b, ok_d = dielectric_walk(adapter, si, packets.direction, gen, in_diel, index=index, ledger=(exits := {}))
        origin = dr.select(in_diel, p + w * EPS, origin)
        point = dr.select(in_diel, p, point)
        direction = dr.select(in_diel, w, direction)
        flux = dr.select(in_diel, packets.flux * b, flux)
        alive |= in_diel & ok_d
        prim = dr.select(in_diel, exits["prim"], prim)
    alive &= dr.all(dr.isfinite(flux)) & (dr.max(flux) > 0)
    keep = compact(alive)
    o, d, f, idx, pt = gather_all(keep, origin, direction, flux, index, point)
    return Departure(Packets(o, d, f), idx, pt, dr.gather(mi.UInt32, prim, keep))


def even_out(si, index, packets, valid, number, light, seed):
    """Packets of equal light in place of the given ones, before they interact: ``number`` of them would carry the RGB flux ``light``. A packet that carries n times
    the light of an equal share is replaced by n copies, one that carries 1/n of it stays with the probability 1/n, and the light of each is scaled so that the
    expected light of every packet is kept (systematic resampling; every colour channel counts by its share of that channel's light). The copies stand at one hit
    and part at the interaction, which draws its own numbers for each. Returns (si, spec index, packets, valid) of the new packets."""
    lit = light > 0
    if not bool(lit.any()):
        return si, index, packets, valid
    flux = to_torch_rgb(packets.flux).double() * bool_torch(valid)[:, None]
    expected = (flux[:, lit] / light[lit]).mean(1) * number
    shift = torch.rand(1, dtype=torch.float64, generator=torch.Generator().manual_seed(int(seed) % (1 << 63))).item()
    edge = torch.cummax(torch.floor(torch.cumsum(expected, 0) + shift), 0).values      # (a parallel sum may step back by a rounding error)
    copies = torch.diff(edge, prepend=edge.new_zeros(1)).long() * (expected > 0)
    lanes = torch.repeat_interleave(torch.arange(len(copies), device=flux.device), copies)
    if not len(lanes):
        return si, index, Packets(mi.Point3f(), mi.Vector3f(), mi.Color3f()), mi.Bool()
    scale = mi.Float((1 / expected[lanes]).to(torch.float32).contiguous())
    lanes = mi.UInt32(mi.Int32(lanes.to(torch.int32)))
    dr.eval(si, index, packets.origin, packets.direction, packets.flux)
    si, index, o, d, f = gather_all(lanes, si, index, packets.origin, packets.direction, packets.flux)
    return si, index, Packets(o, d, f * scale), dr.full(mi.Bool, True, dr.width(lanes))


def trace_light(adapter, count, depth, seed, on_incidence=None, on_departure=None, on_hit=None, allow=None, population=None, settled=3):
    """Physical light tracing. on_incidence(order, Incidence) receives e_order (order 1 = direct); on_departure(order,
    Departure) receives b_order, the response to e_order; on_hit(order, si, index, packets, valid) sees raw hits.
    allow(order, si, index) -> mask of hits whose interaction is allowed at that order (others absorb): the physical
    counterpart of sequence-resolved responses. population: before every interaction the packets are replaced by about so many of
    equal light (even_out): emitters of unequal strength and the losses on the way otherwise leave the later orders to a few strong
    packets among many weak ones. From the interaction ``settled`` on a packet keeps the light it stands for, and their number falls
    with the light. Returns the launched RGB flux."""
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
        if population:
            if order <= settled:
                light = (to_torch_rgb(packets.flux).double() * bool_torch(allowed)[:, None]).sum(0)
            si, index, packets, allowed = even_out(si, index, packets, allowed, population, light, seed * 1000003 + order * 7919 + 1)
            if dr.width(packets.flux) == 0:
                break
        dep = scatter(adapter, si, index, packets, seed * 1000003 + order * 7919, allowed)
        if on_departure is not None:
            on_departure(order, dep)
        packets = dep.packets
    return launched


def surface_cover(adapter):
    """What lies just above surface points, for the exposure of a carrier (coflo.transport.exposure, SceneCover):
    cover(point [N, 3], direction [N, 3], reach [N]) -> bool [N], whether the ray that leaves the point along the
    (unit) direction meets a shape of the adapter's scene within reach. The scene is read at every call."""
    def test(point, direction, reach):
        if not len(point):
            return torch.zeros(0, dtype=torch.bool, device=point.device)
        ray = mi.Ray3f(to_dr3(point, mi.Point3f), to_dr3(direction))
        ray.maxt = mi.Float(reach.to(torch.float32))
        return bool_torch(adapter.scene.ray_test(ray))
    return test


def depart(point, direction, flux):
    """Packets leaving surface points (decoded outgoing state)."""
    return Packets(to_dr3(point + direction * EPS, mi.Point3f), to_dr3(direction), to_dr3(flux, mi.Color3f))


def arrive(point, toward, flux):
    """Packets arriving at surface points from the given directions (decoded incident state)."""
    return Packets(to_dr3(point + toward * 2e-3, mi.Point3f), to_dr3(-toward), to_dr3(flux, mi.Color3f))
