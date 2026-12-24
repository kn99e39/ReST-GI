"""Camera pass of the glass scene: the integrals of TransportCamera with two estimators of lower variance.

TransportCamera finds light that reached a surface through the glass (the caustic) only when the direction sampled at
that surface happens to run through the glass and into the small light. Such a hit is rare and very bright: a pixel
stays dark until its first hit and is far too bright after it, so more and more white pixels appear while the image
accumulates. A smooth glass admits no next-event estimate, but the same light can be followed from its other end:

  caustic  light -> glass excursion -> diffuse surface x1 -> camera. Packets are emitted from the sphere light into the
           cone of the glass sphere, sent through the glass by the same physical walk, and splatted into the pixel
           that sees x1. This replaces the hits of TransportCamera on the same paths (n = 2), it is not added to them.
  glass    at a first hit on the glass the walk is not chosen at random for the first two hits of the boundary: the
           paths that leave at the first hit (reflection), at the second (straight through) and later are all followed,
           with their Fresnel weights.

Everything else (emitters, next-event estimates, the x2 records at which the state is read) is TransportCamera's own
code. Requires what the glass scene has: one convex dielectric object inscribed in a sphere, one sphere light, and no
other specular surface.
"""

import math

import drjit as dr
import mitsuba as mi

from coflo.physical.interop import compact, gather_all, rng
from coflo.physical.tracing import among, dielectric_walk
from coflo.rendering.transport_camera import TransportCamera

EPS = 1e-4
PACKETS_PER_SPP = 1 << 17
LEAVE_AT = (0, 1, None)         # boundary hit at which a followed path leaves the glass; None: any later one


class GlassCamera(TransportCamera):
    """view: camera.PinholeRays; light: dict(center, radius, radiance); glass: dict(center, radius)."""

    def __init__(self, adapter, carrier, spp, seed, batch, view, light, glass, packets_per_spp=PACKETS_PER_SPP):
        super().__init__(adapter, carrier, spp, seed, batch=batch)
        self.view, self.light, self.glass, self.packets = view, light, glass, packets_per_spp
        self._streams = 0
        self._first = False             # the next excursion is the one at x1
        self._leave = None

    def _rng(self, count):
        self._streams += 1
        return rng(count, self.seed * 15485863 + self._streams)

    def _batch(self, ray, pixel, gen, fields, medium_q, out, records=None):
        si = self.a.scene.ray_intersect(ray)
        on_glass = si.is_valid() & among(self.a.shape_index(si), self.diel) & (si.wi.z > 1e-6)
        dr.eval(ray, pixel, on_glass)
        for keep, leaves in ((compact(~on_glass), ("skip",)), (compact(on_glass), LEAVE_AT)):
            n = dr.width(keep)
            if not n:
                continue
            o, d, px = gather_all(keep, ray.o, ray.d, pixel)
            for self._leave in leaves:
                self._first = True
                super()._batch(mi.Ray3f(o, d), px, self._rng(n), fields, medium_q, out, records)
        self._caustic(self.packets * (dr.width(pixel) // self.pixels), out["L2"])

    # ------------------------------------------------------------------------------------------ first hit on the glass
    def _excursion_light(self, si, index, d, gen, active, weight, buffer, pixel):
        first, self._first = self._first, False
        if not first:                           # x2 on the glass: these paths are the caustic's
            return None
        if self._leave == "skip":               # no first hit on the glass in this batch
            return mi.Ray3f(si.p, d), mi.Color3f(0.), mi.Bool(False)
        a = self.a
        pe, we, bw, cont = self._walk(si, d, gen, active)
        ray = mi.Ray3f(pe + we * EPS, we)
        sc = a.scene.ray_intersect(ray, cont)
        em = sc.emitter(a.scene, cont & sc.is_valid())
        lit = cont & sc.is_valid() & dr.neq(em, None)
        self._add(buffer, lit, weight * bw * dr.select(lit, em.eval(sc, lit), 0.), pixel)
        return ray, bw, cont

    def _walk(self, si, d, gen, active):
        """dielectric_walk (radiance) restricted to the paths that leave at boundary hit self._leave, times the
        probability of that choice."""
        ctx = mi.BSDFContext(mi.TransportMode.Radiance)
        cur, w, beta, alive = mi.SurfaceInteraction3f(si), mi.Vector3f(d), mi.Color3f(1.), mi.Bool(active)
        for hit in (0, 1):
            leave = self._leave == hit
            reflect = leave == (hit == 0)       # outside, a path leaves by reflection; inside, by transmission
            cur.wi = cur.to_local(-w)
            # the smooth dielectric reflects for sample1 <= F and reports the probability of its choice as pdf
            bs, value = cur.bsdf().sample(ctx, cur, 0. if reflect else dr.one_minus_epsilon(mi.Float),
                                          mi.Point2f(.5), alive)
            same = bs.wo.z * cur.wi.z > 0
            alive &= (same if reflect else ~same) & (bs.pdf > 0) & dr.all(dr.isfinite(value))
            beta = dr.select(alive, beta * value * bs.pdf, 0.)
            w = dr.select(alive, cur.to_world(bs.wo), w)
            if leave:
                return cur.p, w, beta, alive
            nxt = self.a.scene.ray_intersect(cur.spawn_ray(w), alive)
            alive &= nxt.is_valid()
            cur = nxt
        pe, we, bw, done = dielectric_walk(self.a, cur, w, gen, alive, mode=mi.TransportMode.Radiance)
        return pe, we, beta * bw, alive & done

    # ------------------------------------------------------------------------------------------ caustic
    def _caustic(self, count, buffer):
        """Adds count packets light -> glass -> x1 -> pixel to buffer, scaled as `count / packets` camera samples."""
        a, gen = self.a, self._rng(count)
        opaque = lambda v: [dr.opaque(mi.Float, float(x)) for x in v]
        centre, (radius,) = mi.Point3f(*opaque(self.light["center"])), opaque([self.light["radius"]])
        target, (bound,) = mi.Point3f(*opaque(self.glass["center"])), opaque([self.glass["radius"]])
        n = mi.warp.square_to_uniform_sphere(mi.Point2f(gen.next_float32(), gen.next_float32()))
        y = centre + n * radius
        axis = target - y
        sin2 = dr.minimum(bound * bound / dr.squared_norm(axis), 1.)
        cos_max = dr.sqrt(1 - sin2)
        w = mi.Frame3f(dr.normalize(axis)).to_world(
            mi.warp.square_to_uniform_cone(mi.Point2f(gen.next_float32(), gen.next_float32()), cos_max))
        cos_y = dr.dot(n, w)
        solid = 2 * math.pi * sin2 / (1 + cos_max)
        flux = mi.Color3f(*opaque(self.light["radiance"])) * (cos_y * solid * 4 * math.pi * radius * radius / count)
        si = a.scene.ray_intersect(mi.Ray3f(y + n * EPS, w), cos_y > 0)
        enters = (cos_y > 0) & si.is_valid() & among(a.shape_index(si), self.diel) & (si.wi.z > 1e-6)
        pe, we, bw, done = dielectric_walk(a, si, w, gen, enters)
        s1 = a.scene.ray_intersect(mi.Ray3f(pe + we * EPS, we), enters & done)
        index, ok = self._carrier_hit(s1, enters & done, we)
        x1 = self._surface(index, ok)
        pixel, factor, to_camera, dist, inside = self.view.splat(s1.p)
        x1 &= inside
        shadow = mi.Ray3f(s1.p + s1.n * EPS, to_camera)
        shadow.maxt = dist * (1 - EPS)
        x1 &= ~a.scene.ray_test(shadow, x1)
        # f(x1; light -> camera) times the cosine toward the camera
        f = a.bind(s1, x1).eval(dr.select(x1, s1.wi, mi.Vector3f(0, 0, 1)), s1.to_local(to_camera), x1)
        batch = count / self.packets            # buffers hold sums over camera samples
        self._add(buffer, x1, flux * bw * f * (factor * batch), pixel)
