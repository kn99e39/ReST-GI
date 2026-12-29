"""Camera readout of the camera-independent transport state (manuscript Eqs. 3 and 18).

The state B is any field with radiance(patch, bin, q). The camera-side computation is physical (visibility, the
responses along the camera path, next-event estimates); every order the camera does not own comes from the state it
reads. There are two readouts, which differ in where the state is read and so in which orders the camera owns:

  first hit    trace_first(), render()                    the default readout of CoFLO (owner decision of 2026-12-25)
  second hit   trace(), render(readout="second")          the earlier readout, kept for comparison and for the
                                                          harnesses written against it

trace_first() and trace() run the camera-side computation once and keep the read records; read() then evaluates any
state against them, so states can be read one at a time (or replaced) without repeating the camera-side work.
render() reads several named fields as it goes (H_<name>) and keeps no records.

First-hit readout: the state is read at the first hit whose response is not a delta distribution. A
hit whose whole response is a delta distribution in direction (an ideal mirror, a smooth dielectric boundary) has no
outgoing state the camera could read at a direction; there the camera path is continued by the physical response
(the sampled delta event, or the dielectric excursion) with its throughput T, until it reaches a hit y that is not
of that kind. Ownership of the light paths, by the number n of scattering events that are not such camera-side
delta events:

  EMIT  emitters seen directly or through the delta chain                                    camera (LOW)
  L1    T q(y, w): next-event estimate of the direct scattering at y                 (n = 1)  camera (LOW)
  H     T B(y, w): the outgoing state at y, B = Single-flight + Global states        (n >= 2) state

L2 is not produced: the order n = 2 belongs to the Single-flight state. A path is counted once: light that reaches
y after any scattering (diffuse, glossy, mirror or dielectric senders alike) is in the state at y; light that
reaches y straight from a source is the next-event estimate; a source seen without any non-delta scattering is
EMIT. A response with both delta and non-delta components is read as a whole at the hit (its delta part at the
state's angular resolution) and is not continued. On a medium boundary the state is read at the hit for every order
(q there for n = 1), as in the paragraph above.

Crossing a medium without scattering (TransportCamera(medium_through=True)). The unscattered crossing keeps the
ray's direction: it is the delta term of the medium's response. With medium_through the camera continues it like any
other delta event, with the transmittance exp(-sigma_t x length) as its weight, and what lies behind the medium is
read at the next hit; an emitter seen through it is EMIT. The read on the boundary must then come from states that
hold the scattered term alone there (coflo.transport.compose: coflo_total / explicit_total with continued=True, and
the q they hand out), so that the crossing is counted once. Without it (the default) the boundary's state holds both
terms and the crossing is read at the state's angular resolution.

Narrow lobes (trace_first(min_lobe=...)). The outgoing state of a surface whose reflection lobe is narrower than the
state resolves holds a blurred reflection. A hit whose lobe (coflo.physical.response_sampling.lobe_half_angles) is
narrower than min_lobe is treated as the delta case with two differences that keep the ownership above: the direct
scattering at the hit is still a next-event estimate (L1, with the throughput so far), and an emitter met by the
continuation is not counted (the next-event estimate at the hit already holds it). The continuation is drawn from
the physical response at the hit. The default min_lobe is one direction bin of the carrier (2 pi / nphi: what a bin
of the state can tell apart; owner decision of 2026-12-25); min_lobe=None continues delta responses only.

The camera's direct light (L1) in the first-hit pass. Two measures against its sampling noise, neither changes its
expectation. (1) The two numbers that pick the point on an area emitter at the first hit, or at the first hit after
ideal delta events, follow a (0, 2)-sequence over the samples of a pixel (index: the sample's number within the
camera's spp; scrambled per pixel and seed), so the samples of a pixel cover the emitter evenly instead of
independently. The choices between reflection and refraction where a path enters a dielectric object and where it
first meets the boundary from inside follow another such sequence. (2) At a narrow lobe the next-event
estimate alone is noisy where the lobe points at an emitter: when the response states the density of its own
sampling (``sample_density`` and ``eval_pdf``) and the scene has no point lights, the
next-event estimate and the continuation, which is drawn from the lobe anyway, share the emitter's light by the
power heuristic (multiple importance sampling); the emitter met by the continuation is then counted in L1 with
its share. Without such a density the next-event estimate holds it alone, as stated above. (3) A surface whose
response has a part that is not diffuse (more than COAT of its reflected flux, coflo.physical.response_sampling
.scene_coats) but whose lobe is not narrow, such as car paint, is read at the hit like any other; its direct light is
shared in the same way with a direction drawn from its response, which is followed to the next hit for this alone.

Source light that comes through delta events (TransportCamera(chains=), coflo.transport.delta_chains). The camera
continues its path at delta events and narrow lobes; the light of a source takes the same events on its way to y (the
caustic under a glass object, the light a mirror throws on a wall). Without ``chains`` that light is part of the state,
at the resolution of the state's lattice. With it, the camera reads it from the chains' records as direct light of the
source seen through delta events, so it is of the order n = 1 and part of L1:

  L1    T [ q(y, w) + sum over the arrivals through a chain ]                        (n = 1)  camera (LOW)

and the state must hold neither (coflo.transport.compose: coflo_total / explicit_total with the same ``chains``). The
surfaces at which this pass continues are then those of the chains (one set on both sides); the medium boundary, where
every order is read from the state, takes the chains' light from the state too.

Second-hit readout. For every camera sample, with x1 the first hit and x2 the hit of a direction sampled from the
physical response at x1 (throughput W1 = f cos / pdf):

  EMIT  radiance of an emitter seen directly
  L1    q(x1, w_o): the direct scattering at x1                                             (n = 1)
  L2    W1 q(x2, -w_i): the direct scattering at x2                                         (n = 2)
  H     W1 B(x2, -w_i): the remaining outgoing state queried at x2                          (n >= 3)

The direct scattering at x1 and at x2 is a next-event estimate on diffuse surfaces. On a surface whose response has a part that is not diffuse (more
than COAT of its reflected flux, coflo.physical.response_sampling.scene_coats) and states the density of its own sampling (``sample_density`` and
``eval_pdf``) it is estimated twice, with the weights of the power heuristic (multiple importance sampling): by a direction drawn towards an emitter,
and by a direction drawn from the response that meets an emitter. At x1 the latter is the direction that leads to x2, at x2 it costs one ray. A sharp
reflection on a coat (the paint of a car: a diffuse base under a coat of roughness 0.01) shows an emitter in directions that points drawn on the
emitter hardly ever hit; the next-event estimate alone has the right mean there and a few bright pixels instead of the reflection. With point lights,
which no path can meet, the next-event estimate stands alone.

The camera owns the orders n = 1 and 2 and pays one more ray a sample for it; the response at x1 is integrated
physically, which hides the resolution of the state behind it. The paragraphs below describe this readout.

Medium boundaries: render(readout="second") does not read first hits on the medium boundary; those pixels are
reported in ``medium_first``. With trace() / read(), a first hit on the medium boundary reads the outgoing states
there directly (read(..., where="x1"): q gives n = 1, the Single-flight state n = 2, the Global states n >= 3),
because the medium's outgoing state already is its camera-side response. At x2 on the medium boundary, H reads the
state as on any surface; L2 reads the medium's q (render(): ``medium_q``; read(..., medium_only=True)).

Dielectric domains (adapter.dielectric): the camera-side response at a dielectric boundary is the physical excursion
through it (coflo.physical.tracing.dielectric_walk, radiance mode), one interaction as on the light side. At x1 the
excursion's continuation is the camera path to x2 (W1 = excursion weight); a continuation that reaches an emitter is
direct light at x1 (L1), since a smooth dielectric admits no next-event estimate. At x2 on a dielectric boundary, H reads
the state there as on any surface, and the excursion's continuation to an emitter is L2.

Seeing through dielectric objects (TransportCamera(glass_through=True), second-hit readout). With the excursion counted as the response at
x1, what lies behind a pane is x2 and read from the state, at the resolution of its lattice. With glass_through the camera follows its path
through dielectric objects and counts the surfaces alone: x1 and x2 are the first two hits that do not lie on such an object, before x1 and
between x1 and x2 any number of excursions may take place, and their weights enter the throughput. The states count every excursion as before,
so light that comes to x2 by way of an object is in the Single-flight state there. What the state at x2 cannot hold is the camera's:

  EMIT  an emitter seen directly or through objects
  L1    the direct scattering at x1: of the light that comes straight (as above), and of the light of an emitter that comes to x1 through
        objects. The latter is estimated twice as well: the sampled direction at x1 is followed through the object and may meet an emitter,
        and a direction drawn towards an emitter as if the objects were not there is followed in the same way (the excursion decides where
        it ends). A thin pane hardly turns the light, so most of the second kind arrive.

trace() then also returns the buffer ``open``: the share of a pixel's samples that were still on an object after PASSES excursions and were
given up, before x1 or between x1 and x2.

medium_excursion=True treats the medium in the same way: the camera-side response at its boundary is the physical walk
through it (coflo.physical.tracing.medium_walk; with isotropic scattering and equal indices the walk is its own
adjoint). First hits on the medium then show the scene behind the excursion instead of the lattice state of the
boundary, whose node spacing blurs detail of the object finer than its patches; no "x1" records are made.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

from ..physical.carrier_address import carrier_address
from ..physical.emission import direct_light
from ..physical.interop import compact, gather_all, index_torch, rng, to_dr3, to_torch3, to_torch_rgb
from ..physical.response_sampling import scene_coats, scene_lobes
from ..physical.tracing import absorption, among, dielectric_specs, dielectric_walk, facing, medium_spec_index, medium_walk

CHUNK = 1 << 20
COAT = .02                  # share of a surface's reflected flux that is not diffuse from which on its direct light is estimated in both ways
PASSES = 8                  # excursions through dielectric objects in a row that glass_through follows


def pixel_count(resolution):
    """Pixels of a film: resolution is the edge of a square film or (width, height)."""
    if isinstance(resolution, (tuple, list)):
        return int(resolution[0]) * int(resolution[1])
    return int(resolution) * int(resolution)


class TransportCamera:
    """Buffers are [pixels, 3] in the adapter's pixel order (row-major: pixel = y * width + x)."""

    # the first-hit pass addresses its read points itself (see __init__): True, in the precision of the hit points;
    # "double", in the carrier's arithmetic (equal to carrier.address to rounding, several ms a pass more); False
    kernel_address = True

    def __init__(self, adapter, carrier, spp, seed, batch=4, medium_excursion=False, connect=False,
                 medium_through=False, sequence=None, material=None, chains=None, glass_through=False):
        """connect: excursions through the walked medium and through rough dielectrics find the emitters by connections
        from every event inside them instead of by chance (same mean, far less noise at small emitters).
        medium_through: the first-hit pass continues the unscattered crossing of the medium itself (see the module
        text); the states read on the boundary must then hold the scattered term alone.
        sequence: (key, first) for the stratified numbers of the first-hit pass (module text, "direct light"): this
        camera's samples are the points first, first + 1, ... of the sequences that ``key`` scrambles. A caller that
        adds up the images of several cameras gives all of them one key and the number of samples taken so far, so
        that the samples of all of them together cover the emitter evenly. Default: (seed, 0).
        material: (si, surface index, active) -> (group mi.Int32, scale mi.Color3f), the group_scale function of the
        scene's spatial weights at a surface interaction (also settable as the attribute ``material``). The first-hit
        pass then keeps the material of every read point in its records, and a read state (MaterialField) takes it
        from there; without it the read state finds the material of each record again from the record's address,
        which costs the inverse chart map and one more ray a record.
        chains: the DeltaChains of the scene at its current poses (see the module text); the first-hit pass alone
        uses them, with states composed with the same chains.
        glass_through: the second-hit pass continues through dielectric objects without counting them (see the module
        text, "Seeing through dielectric objects"); the first-hit pass always does."""
        self.a, self.car, self.spp, self.seed, self.batch = adapter, carrier, spp, seed, batch
        self.material = material
        self.chains = None if chains is None or chains.empty else chains
        # the first-hit pass addresses its read points on analytic surfaces inside its kernel (carrier_address); the
        # records then hold (patch, bin, q) and read() asks the carrier only for the points on mesh surfaces
        self.address = carrier_address(carrier, self.kernel_address == "double") if self.kernel_address else None
        self.sequence = (int(seed), 0) if sequence is None else (int(sequence[0]), int(sequence[1]))
        self.res = adapter.resolution
        self.pixels = pixel_count(adapter.resolution)
        self.medium = medium_spec_index(adapter)
        self.diel = dielectric_specs(adapter)
        self.walked = medium_excursion and self.medium is not None
        self.through = bool(medium_through) and self.medium is not None
        rough = [d.get("alpha", 0.) for d in (getattr(adapter, "dielectrics", None) or [])]
        self.connect_glass = connect and bool(rough) and min(rough) > 0
        self.see_through = bool(glass_through) and bool(self.diel)
        if self.see_through and adapter.spots:
            raise ValueError("glass_through needs sources that a path can meet (no point lights)")
        self.connect_medium = connect and self.walked and self.a.medium.get("boundary") is adapter.scene
        if connect and self.walked and not self.connect_medium:
            raise ValueError("connect needs a medium that is walked in the adapter's own scene")
        self.environment = adapter.scene.environment() is not None
        # see "The camera's direct light" in the module text
        self.shared_light = not adapter.spots
        self.stratified_light = True
        self._lane_order = None                         # the order of the adapter's rays, see _light_samples
        self._sums = {}                                 # per-pixel sums of the running first-hit batch, see _sum

    def _carrier_hit(self, si, active, direction):
        a = self.a
        index = a.shape_index(si)
        facing(a, si, index, direction)                 # two-sided surfaces scatter on the side they are hit from
        ok = active & si.is_valid() & (index < len(a.specs)) & (si.wi.z > 1e-6)
        ok &= dr.eq(si.emitter(a.scene, si.is_valid()), None)
        return index, ok

    def _optical(self, index):
        return among(index, self.diel + ([self.medium] if self.walked else []))

    def _surface(self, index, ok):
        return ok & ~among(index, self.diel + ([] if self.medium is None else [self.medium]))

    def _excursion_light(self, si, index, d, gen, active, weight, buffer, pixel):
        """Camera-side excursion through the dielectric (and, with medium_excursion, the medium) at active hits; a continuation reaching an emitter adds weight x excursion
        weight x emitted radiance to buffer. Returns (continuation ray, excursion weight, continued mask)."""
        a = self.a
        step = mi.Float(1e-4)
        pe, we, bw, cont = mi.Point3f(si.p), mi.Vector3f(d), mi.Color3f(0.), mi.Bool(False)
        chance = mi.Bool(True)                          # exits whose emitter is found by chance
        if self.diel and not self.see_through:
            inside = active & among(index, self.diel)
            led = dict(light=self.connect_glass)
            pe, we, bw, done = dielectric_walk(a, si, d, gen, inside, mode=mi.TransportMode.Radiance, index=index, ledger=led)
            cont = inside & done
            if self.connect_glass:
                self._add(buffer, inside, weight * led["direct"], pixel)
                chance &= ~inside
        if self.walked:
            inside = active & dr.eq(index, self.medium)
            led = dict(measure=False, light=self.connect_medium)
            pm, wm, bm, scattered = medium_walk(a, si.p, d, gen, inside, led)
            if self.connect_medium:
                self._add(buffer, inside, weight * led["direct"], pixel)
                chance &= ~(inside & scattered)
            pe, we, bw = dr.select(inside, pm, pe), dr.select(inside, wm, we), dr.select(inside, bm, bw)
            cont |= inside & (dr.max(bm) > 0)
            step = dr.select(inside, float(a.medium.get("offset", 1e-4)), step)
        ray = mi.Ray3f(pe + we * step, we)
        sc = a.scene.ray_intersect(ray, cont)
        em = sc.emitter(a.scene, cont & sc.is_valid())
        lit = cont & chance & sc.is_valid() & dr.neq(em, None)
        self._add(buffer, lit, weight * bw * dr.select(lit, em.eval(sc, lit), 0.), pixel)
        return ray, bw, cont

    def _delta_light(self, sc, weight, active, buffer, pixel):
        """Light scattered once by a delta response. A next-event estimate is zero there (the response of a sampled
        light direction is zero), so the delta direction is followed instead: sc is the intersection of that
        continuation, and an emitter it meets adds weight x emitted radiance to buffer."""
        a = self.a
        if self.environment:
            em = sc.emitter(a.scene, active)
            lit = active & dr.neq(em, None)
        else:
            em = sc.emitter(a.scene, active & sc.is_valid())
            lit = active & sc.is_valid() & dr.neq(em, None)
        self._add(buffer, lit, weight * dr.select(lit, em.eval(sc, lit), 0.), pixel)

    def _coats(self):
        """Marks (one per surface and one for no surface) of the surfaces whose direct light is estimated by directions drawn towards the emitters and by
        directions drawn from the response; None when the scene has none, and with point lights."""
        if not self.shared_light:
            return None
        marks = (scene_coats(self.a, self.car) > COAT).to(torch.int32)
        return mi.UInt32(mi.Int32(torch.cat((marks, marks.new_zeros(1))))) if bool(marks.any()) else None

    def _coated(self, marks, index, active):
        return active & dr.neq(dr.gather(mi.UInt32, marks, dr.minimum(index, len(self.a.specs)), active), 0)

    @staticmethod
    def _states_density(response):
        return hasattr(response, "eval_pdf") and hasattr(response, "sample_density")

    @staticmethod
    def _share(own, other):
        """Power heuristic: the weight of a direction drawn with the density own (infinite for a delta event) that the other way draws with the density other."""
        ratio = other / dr.maximum(own, 1e-30)
        return dr.select(dr.isfinite(own), 1. / (1. + ratio * ratio), 1.)

    def _light_drawn(self, si, response, wi, gen, active, both=None):
        """(lit, f cos(w) x radiance / density of w) for a direction w drawn towards an emitter: the next-event estimate. both: hits where directions drawn
        from the response find the emitters too (_light_met) and it takes its share of the light."""
        wl, value, lit, drawn = direct_light(self.a, si, gen, active, density=True)
        to = si.to_local(wl)
        towards = lit & (to.z > 1e-7)
        if both is None:
            return lit, value * response.eval(wi, to, towards)
        f, own = response.eval_pdf(wi, to, towards)
        return lit, value * f * dr.select(both, self._share(drawn, own), 1.)

    def _light_met(self, si, hit, weight, density, active, buffer, pixel):
        """The other share: active directions drawn from the response at si with the density (infinite for a delta event, which no next-event estimate
        finds) and the weight f cos / density, whose ray ends at hit. Those that met an emitter add their light to buffer."""
        scene = self.a.scene
        met = active if self.environment else active & hit.is_valid()
        met &= dr.neq(hit.emitter(scene, met), None)
        other = scene.pdf_emitter_direction(si, mi.DirectionSample3f(scene, hit, si), met)
        self._delta_light(hit, weight * self._share(density, other), met, buffer, pixel)

    def _past_glass(self, ray, gen, active, out, pixel):
        """The first hit of the rays that does not lie on a dielectric object; an object on the way is passed by the physical excursion
        through it (dielectric_walk). Returns (hit, the ray that reached it, weight of the excursions, whether there was one, active): a lane
        that is lost inside an object, or still on one after PASSES excursions (counted in out["open"]), is no longer active."""
        a = self.a
        ray, active, weight, passed = mi.Ray3f(ray), mi.Bool(active), mi.Color3f(1.), mi.Bool(False)
        for k in range(PASSES + 1):
            si = a.scene.ray_intersect(ray, active)
            index = a.shape_index(si)
            on = active & among(index, self.diel)
            dr.eval(si, index, on, ray, weight, passed, active, gen.state)
            if not dr.any(on):
                break
            if k == PASSES:
                if out is not None:
                    self._add(out["open"], on, mi.Color3f(1.), pixel)
                active &= ~on
                break
            point, w, b, done = dielectric_walk(a, si, ray.d, gen, on, mode=mi.TransportMode.Radiance, index=index)
            ray = mi.Ray3f(dr.select(on, point + w * 1e-4, ray.o), dr.select(on, w, ray.d))
            weight = dr.select(on, weight * b, weight)
            passed |= on
            active &= ~on | (done & (dr.max(b) > 0))
        return si, ray, weight, passed, active

    def _straight(self, si, w, active, rounds=4 * PASSES):
        """(first hit off the dielectric objects on the straight line from si along w, its distance, whether the line crosses an object): the line
        as if the objects were not there."""
        a = self.a
        ray, before, crossed, active = si.spawn_ray(w), mi.Float(0.), mi.Bool(False), mi.Bool(active)
        for k in range(rounds + 1):
            hit = a.scene.ray_intersect(ray, active)
            on = active & among(a.shape_index(hit), self.diel)
            dr.eval(hit, on, ray, before, crossed, active)
            if k == rounds or not dr.any(on):
                break
            after = hit.spawn_ray(w)
            ray = mi.Ray3f(dr.select(on, after.o, ray.o), dr.select(on, after.d, ray.d))
            before = dr.select(on, before + hit.t, before)
            crossed |= on
        return hit, before + hit.t, crossed & ~on

    def _area_light(self, hit, active):
        """The hits (active) on an emitter that is not the environment."""
        return active & hit.is_valid() & dr.neq(hit.emitter(self.a.scene, active & hit.is_valid()), None)

    def _light_through_glass(self, si, response, wi, active, weight, gen, out, pixel):
        """The share of L1 that comes to si through dielectric objects and is found by directions drawn towards the emitters (glass_through; the
        other share is that of the sampled directions, _shared_with_lights). A direction counts here when the straight line along it reaches the drawn
        point of the emitter across at least one object and nothing else."""
        scene = self.a.scene
        ds, _ = scene.sample_emitter_direction(si, mi.Point2f(gen.next_float32(), gen.next_float32()), False, active)
        to = si.to_local(ds.d)
        on = active & (ds.pdf > 0) & (to.z > 1e-7) & (dr.dot(ds.d, ds.n) < 0)
        dr.eval(on, ds, gen.state)
        hit, far, crossed = self._straight(si, ds.d, on)
        on &= crossed & self._area_light(hit, on) & dr.eq(hit.emitter(scene, on), ds.emitter)
        on &= dr.abs(far - ds.dist) < 1e-2 * ds.dist + 2e-3            # the offsets of the crossings add up
        f, own = response.eval_pdf(wi, to, on)
        on &= dr.max(f) > 0
        dr.eval(on, f, own)
        if not dr.any(on):
            return
        end, _, b, _, alive = self._past_glass(si.spawn_ray(ds.d), gen, on, None, pixel)
        self._delta_light(end, weight * b * f / (ds.pdf + own), alive & on, out["L1"], pixel)

    def _shared_with_lights(self, si, w, density, active):
        """Weight of a direction w, sampled at si with the density, whose path met an emitter through dielectric objects: the balance heuristic with
        _light_through_glass, 1 where that one never draws the direction (or for a delta event, density infinite)."""
        scene = self.a.scene
        hit, _, crossed = self._straight(si, w, active)
        both = active & crossed & self._area_light(hit, active)
        other = scene.pdf_emitter_direction(si, mi.DirectionSample3f(scene, hit, si), both)
        return dr.select(both & dr.isfinite(density), density / dr.maximum(density + other, 1e-30), 1.)

    def _query(self, field, surface, point, w, weight, prim=None, material=None, address=None):
        out = torch.zeros(len(surface), 3, dtype=torch.float64, device="cuda")
        for s in range(0, len(surface), CHUNK):
            sl = slice(s, s + CHUNK)
            if address is None:
                patch, bins, q, _ = self.car.address(surface[sl], point[sl], w[sl], None if prim is None else prim[sl])
            else:
                patch, bins, q = (x[sl] for x in address)
            known = {} if material is None else dict(material=(material[0][sl], material[1][sl]))
            out[sl] = field.radiance(patch, bins, q, **known).to(torch.float64) * weight[sl]
        return out

    def _addresses(self, rec):
        """(patch, bin, q) of the read records made by the first-hit pass with its kernel address, or None. The
        records on mesh surfaces, which the kernel leaves open, are asked from the carrier here, once per record set."""
        address = rec.get("address")
        if address is None:
            return None
        known, patch, bins, q = address
        rows = torch.nonzero(~known)[:, 0]
        prim = rec.get("prim")
        for s in range(0, len(rows), CHUNK):
            r = rows[s:s + CHUNK]
            patch[r], bins[r], q[r], _ = self.car.address(rec["surface"][r], rec["point"][r], rec["direction"][r],
                                                         None if prim is None else prim[r])
        known[rows] = True
        return patch, bins, q

    def trace(self, reads=None):
        """Camera-side pass of the second-hit readout, without any state: EMIT, L1, L2 and medium_first buffers, plus the x2 query records
        (surface, point, direction toward x1, W1, pixel) that read() evaluates against any state. A state can then be
        read, or replaced, without repeating the camera-side computation. reads: the number of samples a pixel that get records (default: all;
        0: the camera's own part alone), as in trace_first."""
        a, n = self.a, self.pixels
        reads = self.spp if reads is None else max(0, min(int(reads), self.spp))
        out = {k: torch.zeros(n, 3, dtype=torch.float64, device="cuda")
               for k in ("EMIT", "L1", "L2", "medium_first") + (("open",) if self.see_through else ())}
        records = []
        done = 0
        while done < self.spp:
            b = min(self.batch, self.spp - done)
            if done < reads:
                b = min(b, reads - done)
            a.reseed(self.seed * 100003 + done + 13)
            ray, pixel = a.rays(self.seed * 7919 + done, b)
            gen = rng(dr.width(pixel), self.seed * 104729 + done + 1)
            self._batch(ray, pixel, gen, {}, None, out, records if done < reads else None)
            done += b
        x2 = [r[1:] for r in records if r[0] == "x2"]
        x1 = [r[1:] for r in records if r[0] == "x1"]
        cat = lambda rows, i: torch.cat([r[i] for r in rows]) if rows else None
        samples = dict(surface=cat(x2, 0), point=cat(x2, 1), direction=cat(x2, 2), weight=cat(x2, 3), pixel=cat(x2, 4),
                       on_medium=cat(x2, 5), prim=cat(x2, 6), count=reads)
        samples["x1"] = dict(surface=cat(x1, 0), point=cat(x1, 1), direction=cat(x1, 2), weight=cat(x1, 3),
                             pixel=cat(x1, 4))
        return {k: v / self.spp for k, v in out.items()}, samples

    def trace_first(self, max_delta=8, min_lobe="bin", reads=None):
        """Camera-side pass of the first-hit readout, without any state: buffers EMIT and L1, the masks medium_first
        (fraction of samples read on the medium boundary) and open (fraction whose chain did not end within
        max_delta events), plus the read records at y in the format of trace()'s x2 records, so read(samples, field)
        gives H = T B(y, w) for any outgoing state and read(samples, q, medium_only=True) the medium's n = 1.
        min_lobe (radians, or "bin" for one direction bin of the carrier, the default): also continue the path at
        hits whose reflection lobe is narrower (see the module text); None: delta responses only. Not used with
        ``chains``: the path is then continued at their surfaces.
        reads: the number of samples a pixel that get a read record (default: all). The state is smooth where the
        camera's direct light is not, so the camera's own part can take more samples than the read: H is then the mean
        over the first ``reads`` samples of each pixel, EMIT and L1 over all of them (every sample is an estimate of
        each part by itself, so the image keeps its expectation). 0: the camera's own part alone."""
        return self._first_pass(max_delta, min_lobe, reads)

    @staticmethod
    def _samples(records, reads):
        cat = lambda i: torch.cat([r[i] for r in records]) if records else None
        material = address = None                               # (group, scale) of the read points (see __init__)
        if records and records[0][7] is not None:
            material = tuple(torch.cat([r[7][k] for r in records]) for k in range(2))
        if records and records[0][8] is not None:               # (known, patch, bin, q): the kernel's addresses
            address = tuple(torch.cat([r[8][k] for r in records]) for k in range(4))
        samples = dict(surface=cat(0), point=cat(1), direction=cat(2), weight=cat(3), pixel=cat(4), on_medium=cat(5),
                       prim=cat(6), count=reads, material=material, address=address)
        samples["x1"] = dict(surface=None, point=None, direction=None, weight=None, pixel=None)
        return samples

    def _first_pass(self, max_delta, min_lobe, reads, each=None):
        """trace_first. each: a function of the read records of one kernel pass (in the format of the returned
        samples), called as they come; the records are then not kept and the returned samples are empty."""
        a, n = self.a, self.pixels
        reads = self.spp if reads is None else max(0, min(int(reads), self.spp))
        lobe, narrow = None, None
        if self.chains is not None:                             # one set of surfaces for the camera and the chains
            if reads == 0:
                raise ValueError("the chains' light at read points of mesh surfaces is taken from their read records: reads must not be 0")
            if self.chains.revision != self.car.pose_revision:
                raise RuntimeError("the chains belong to other poses of the carrier: trace() them again")
            narrow = self.chains.surfaces.to(torch.int32)
            narrow[self.diel] = 0                               # a dielectric boundary is continued by its own walk
        elif min_lobe is not None:
            limit = 2 * math.pi / self.car.nphi if isinstance(min_lobe, str) else float(min_lobe)
            narrow = (scene_lobes(a, self.car) < limit).to(torch.int32)
        if narrow is not None and bool(narrow.any()):           # no surface of the scene has such a lobe: nothing to mark
            lobe = mi.UInt32(mi.Int32(torch.cat((narrow, narrow.new_zeros(1)))))
        coat = self._coats()
        out = {k: torch.zeros(n, 3, dtype=torch.float64, device="cuda") for k in ("EMIT", "L1", "medium_first", "open")}
        records = []
        done = 0
        while done < self.spp:
            b = min(self.batch, self.spp - done)
            if done < reads:
                b = min(b, reads - done)
            a.reseed(self.seed * 100003 + done + 13)
            ray, pixel = a.rays(self.seed * 7919 + done, b)
            gen = rng(dr.width(pixel), self.seed * 104729 + done + 1)
            held = len(records)
            self._batch_first(ray, pixel, gen, out, records if done < reads else None, max_delta, lobe, first=done, coat=coat)
            if self.chains is not None:
                self._chain_light_open(records[held:], out, self.spp / reads)
            done += b
            if each is not None and records:
                each(self._samples(records, reads))
                records.clear()
        return {k: v / self.spp for k, v in out.items()}, self._samples(records, reads)

    def _chain_light(self, si, wi, response, address, active, number, beta, buffer, pixel):
        """The source's light that comes to the read points (active) through delta chains, scattered towards the
        camera: the chains' irradiance at the address, with a direction of arrival drawn by ``number``."""
        known, patch, _, q = address
        E, w, has = self.chains.look_up(patch, q[0], q[1], number, active & known)
        w = si.to_local(w)
        has &= w.z > 1e-3
        f = response.eval(wi, dr.select(has, w, mi.Vector3f(0, 0, 1)), has)          # f times the arrival's cosine,
        self._sum(buffer, has, beta * E * f / dr.maximum(w.z, 1e-3), pixel)          # which the irradiance holds already

    def _chain_light_open(self, records, out, share):
        """_chain_light at the read points the kernel could not address (mesh surfaces): from the read records of a
        batch, whose addresses are asked from the carrier here and kept. share: camera samples a read record."""
        a, car = self.a, self.car
        for surface, point, direction, weight, pixel, on_medium, prim, _, address in records:
            rows = torch.nonzero(~on_medium if address is None else ~on_medium & ~address[0])[:, 0]
            if not len(rows):
                continue
            surface, point, direction, prim = (x[rows] for x in (surface, point, direction, prim))
            patch, bins, q, _ = car.address(surface, point, direction, prim)
            if address is not None:
                address[0][rows], address[1][rows], address[2][rows], address[3][rows] = True, patch, bins, q
            on = torch.nonzero(self.chains.level[patch] >= 0)[:, 0] if len(self.chains) else rows[:0]
            if not len(on):
                continue
            rows, point, direction, patch, q = (x[on] for x in (rows, point, direction, patch, q))
            si = a.scene.ray_intersect(mi.Ray3f(to_dr3(point + direction * 1e-3, mi.Point3f), to_dr3(-direction)))
            index = a.shape_index(si)
            si = facing(a, si, index, to_dr3(-direction))
            ok = si.is_valid() & dr.eq(index, mi.UInt32(mi.Int32(surface[on].to(torch.int32)))) & (si.wi.z > 1e-6)
            at = (ok, mi.UInt32(mi.Int32(patch.to(torch.int32))), None, [mi.Float(q[:, k].float().contiguous()) for k in range(2)])
            gen = rng(len(rows), self.seed * 32452843 + 11)
            wi = dr.select(ok, si.wi, mi.Vector3f(0, 0, 1))
            self._chain_light(si, wi, a.bind(si, ok), at, ok, gen.next_float32(), to_dr3(weight[rows] * share, mi.Color3f),
                              out["L1"], mi.UInt32(mi.Int32(pixel[rows].to(torch.int32))))
            self._flush()

    def _light_samples(self, pixel, first):
        """The numbers that pick the emitter point at the first hit of every lane, those that draw the direction of a
        continuation there and, with dielectric objects, those that choose between reflection and refraction at the
        first two events on such an object: for each of them, points first, first + 1, ... of a (0, 2)-sequence for
        the samples of a pixel, scrambled per pixel and seed. None when the adapter's rays come in neither of the two
        known orders (then the caller draws them independently)."""
        lanes = dr.width(pixel)
        per = lanes // self.pixels
        if not self.stratified_light or per * self.pixels != lanes:
            return None
        lane = dr.arange(mi.UInt32, lanes)
        if self._lane_order is None:                    # a pixel's samples side by side, or one sample of every pixel
            self._lane_order = ("pixel" if bool(dr.all(dr.eq(pixel, lane // per))) else         # after the other
                                "sample" if bool(dr.all(dr.eq(pixel, lane % self.pixels))) else "")
        if not self._lane_order:
            return None
        key, start = self.sequence
        index = (lane % per if self._lane_order == "pixel" else lane // self.pixels) + dr.opaque(mi.UInt32, first + start)
        pair = []
        for k in (97, 389) + ((769,) if self.diel else ()):     # one scrambled sequence for each
            s1, s2 = mi.sample_tea_32(dr.opaque(mi.UInt32, (key * 2654435761 + k) & 0xffffffff), pixel)
            pair.append(mi.Point2f(mi.radical_inverse_2(index, s1), mi.sobol_2(index, s2)))
        return pair

    # the depths of the first-hit pass as one recorded loop (_batch_loop); False: one kernel a depth (_batch_first)
    depth_loop = True

    def _loops(self, lobe, max_delta):
        """Whether the first-hit batch runs as one recorded loop: once a batch that ran depth by depth has gone
        past its first depth (kept with the carrier, with what the adapter's responses offer). A pass that ends at
        its first depth is one recording either way, and the loop adds a little to it. Not where the scene has
        switched Dr.Jit's loop recording off (responses that leave the kernel, such as a network evaluated in
        torch): the loop would then run as one kernel a depth again."""
        known = self.car.__dict__.get("_first_hit_responses")
        if not self.depth_loop or max_delta < 1 or known is None:
            return False
        return known["depths"] > 1 and dr.flag(dr.JitFlag.LoopRecord)

    def _batch_loop(self, ray, pixel, gen, out, records, max_delta, lobe, first, coat=None):
        """_batch_first with all its depths in one recorded loop. Dr.Jit records a kernel in Python on every call,
        and that recording is what the pass costs (the lanes are nearly free): depth by depth, every depth is
        recorded again, also the late ones that a handful of lanes reach. A recorded loop is recorded once whatever
        the number of depths. What had to leave the body for it: the read records are written into slots of each
        lane inside the loop (a lane has one read point, two when it crosses the medium) and taken out once after
        it; the counts of medium and open lanes are sums of the kernel like EMIT and L1; the stratified numbers of
        the first depth are selected by the depth, with the random stream left where the depth-by-depth pass leaves
        it. Every lane draws the numbers it drew before, but in a scene with dielectric objects: there the events on
        the boundary, from outside and from inside, are steps of this loop, by the rules of dielectric_walk (the
        excursion counts as one depth, however many events it has inside). A lane with more read points than slots:
        the batch is run again with one slot more (kept with the carrier)."""
        store = self.car.__dict__
        slots = 0 if records is None else store.get("_first_hit_slots", 2 if self.through else 1)
        start = mi.UInt64(gen.state)
        while not self._loop_pass(ray, pixel, gen, out, records, max_delta, lobe, first, slots, coat):
            slots += 1
            store["_first_hit_slots"] = slots
            gen.state = mi.UInt64(start)
            self._sums = {}

    def _loop_pass(self, ray, pixel, gen, out, records, max_delta, lobe, first, slots, coat=None):
        a = self.a
        lanes = dr.width(pixel)
        lane = dr.arange(mi.UInt32, lanes)
        picks = self._light_samples(pixel, first)
        shares = (lobe is not None or coat is not None) and self.shared_light and self.car.__dict__["_first_hit_responses"]["density"]
        coat = coat if shares else None
        for k in ("EMIT", "L1", "medium_first", "open"):
            self._sums[id(out[k])] = (out[k], [dr.zeros(mi.Float64, out[k].shape[0]) for _ in range(3)])
        buffers = {}

        def put(name, value, where, mask):
            if name not in buffers:
                buffers[name] = dr.empty(type(value), slots * lanes)
            dr.scatter(buffers[name], value, where, mask)

        o, d = mi.Point3f(ray.o), mi.Vector3f(ray.d)
        beta, active, count = mi.Color3f(1.), mi.Bool(True), mi.Bool(True)
        depth, taken = mi.UInt32(0), mi.UInt32(0)
        part, part_drawn, part_origin = mi.Bool(False), mi.Float(0.), mi.Point3f(0.)
        within, events = mi.UInt32(0), mi.UInt32(0)     # the dielectric object the path is inside of (index + 1), its events there
        if self.diel:
            many = getattr(a, "dielectrics", None)
            rounds = int((many[0] if many else a.dielectric).get("max_internal", 32))
        ending = mi.Bool(False)                 # the direction was drawn at a coat: followed to its next hit for the emitters alone
        # only what the body changes: a state the body leaves alone makes Dr.Jit record the body a second time
        state = lambda: ((o, d, beta, active, count, depth, gen.state) + ((taken,) if slots else ())
                         + ((part, part_drawn, part_origin) if shares else ()) + ((within, events) if self.diel else ())
                         + ((ending,) if coat is not None else ()))
        loop = mi.Loop("first-hit depths", state)
        while loop(active):
            ray = mi.Ray3f(o, d)
            opening = dr.eq(depth, 0)
            si = a.scene.ray_intersect(ray, active)
            if self.environment:
                em = si.emitter(a.scene, active)
                seen = active & count & dr.neq(em, None)
            else:
                em = si.emitter(a.scene, active & si.is_valid())
                seen = active & count & si.is_valid() & dr.neq(em, None)
            self._sum(out["EMIT"], seen, beta * dr.select(seen, em.eval(si, seen), 0.), pixel)
            if shares:
                met = active & part & dr.neq(em, None)
                if not self.environment:
                    met &= si.is_valid()
                at = dr.zeros(mi.Interaction3f, lanes)
                at.p = part_origin
                other = a.scene.pdf_emitter_direction(at, mi.DirectionSample3f(a.scene, si, at), met)
                self._sum(out["L1"], met, beta * dr.select(met, em.eval(si, met), 0.) * self._share(part_drawn, other), pixel)
            if coat is not None:
                active &= ~ending
            index, ok = self._carrier_hit(si, active, d)
            on_diel = inside = mi.Bool(False)
            if self.diel:                               # the boundary from outside, and from inside on the way through
                inside = active & dr.neq(within, 0) & si.is_valid() & dr.eq(within, index + 1)
                on_diel = inside | (dr.eq(within, 0) & ok & among(index, self.diel))
                ok &= dr.eq(within, 0)                  # another object inside this one is not its boundary: the path ends
            on_medium = ok & dr.eq(index, self.medium) if self.medium is not None else mi.Bool(False)
            surface = ok & ~on_medium & ~on_diel
            response = a.bind(si, surface)
            delta = getattr(response, "delta", None)
            mirror = surface & delta(surface) if delta is not None else mi.Bool(False)
            narrow = mi.Bool(False)
            if lobe is not None:
                narrow = surface & ~mirror & dr.neq(dr.gather(mi.UInt32, lobe, dr.minimum(index, len(a.specs)), surface), 0)
            coated = mi.Bool(False)
            if coat is not None:
                coated = self._coated(coat, index, surface & ~mirror & ~narrow & (depth < max_delta))
            wi = dr.select(surface, si.wi, mi.Vector3f(0, 0, 1))
            lit_at = surface & ~mirror
            sample = None
            if picks and not a.spots:                   # the stratified numbers at the first hit off ideal delta events
                before = mi.UInt64(gen.state)
                fresh = mi.Point2f(gen.next_float32(), gen.next_float32())
                sample = mi.Point2f(dr.select(count, picks[0], fresh))
                gen.state = mi.UInt64(dr.select(opening, before, gen.state))
            wl, value, lit, drawn = direct_light(a, si, gen, lit_at, sample=sample, density=True)
            towards = lit & (si.to_local(wl).z > 1e-7)
            if not shares:
                f = response.eval(wi, si.to_local(wl), towards)
            else:
                f, other = response.eval_pdf(wi, si.to_local(wl), towards)
                f = f * dr.select(narrow | coated, self._share(drawn, other), 1.)
            self._sum(out["L1"], lit, beta * value * f, pixel)
            read = (lit_at & ~narrow) | on_medium
            through = on_medium if self.through else mi.Bool(False)
            go = mirror | narrow | through | (on_diel & ~inside)
            toward = si.to_world(si.wi)
            address = self.address(index, si.p, toward, read) if self.address is not None and (slots or self.chains is not None) else None
            if self.chains is not None and address is not None:
                self._chain_light(si, wi, response, address, read & ~on_medium, gen.next_float32(), beta, out["L1"], pixel)
            self._sum(out["medium_first"], on_medium, mi.Color3f(1.), pixel)
            self._sum(out["open"], go & dr.eq(depth, max_delta), mi.Color3f(1.), pixel)
            if slots:
                write, where = read & (taken < slots), lane + taken * lanes
                put("surface", mi.Int32(index), where, write)
                put("prim", mi.Int32(si.prim_index), where, write)
                put("medium", mi.Int32(dr.select(on_medium, 1, 0)), where, write)
                for name, v in (("point", si.p), ("direction", toward), ("weight", beta)):
                    for c in range(3):
                        put(name + str(c), v[c], where, write)
                if address is not None:
                    known, patch, bins, q = address
                    put("known", mi.Int32(dr.select(known, 1, 0)), where, write)
                    put("patch", mi.Int32(patch), where, write)
                    put("bin", mi.Int32(bins), where, write)
                    for c in range(4):
                        put("q" + str(c), q[c], where, write)
                if self.material is not None:
                    group, scale = self.material(si, index, read)
                    scale = mi.Color3f(scale)
                    put("group", mi.Int32(group), where, write)
                    for c in range(3):
                        put("scale" + str(c), scale[c], where, write)
                taken = taken + dr.select(read, mi.UInt32(1), mi.UInt32(0))
            u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            if picks:
                u2 = mi.Point2f(dr.select(opening, picks[1], u2))
            if delta is not None or lobe is not None or coat is not None:
                follow = mirror | narrow | coated
                wo, drawn, w, sampled = (response.sample_density if shares else response.sample)(wi, u1, u2, follow)
                sampled &= follow
                nxt = si.spawn_ray(si.to_world(wo))
            else:
                w, sampled, nxt = mi.Color3f(1.), mi.Bool(False), ray
            count = mirror | through | on_diel
            if shares:
                part, part_drawn, part_origin = (narrow | coated) & sampled, mi.Float(drawn), mi.Point3f(si.p)
            if coat is not None:
                ending = coated & sampled
            if self.diel:
                if picks:                               # reflection or refraction: on entering, then at the first event inside
                    u1 = dr.select(on_diel & opening, picks[2].x, u1)
                    u1 = dr.select(inside & dr.eq(events, 1) & dr.eq(depth, 1), picks[2].y, u1)
                bs, share = si.bsdf().sample(mi.BSDFContext(mi.TransportMode.Radiance), si, u1, u2, on_diel)
                share = mi.Color3f(share)
                sigma = absorption(a, index)
                if sigma is not None:                   # the way inside an absorbing object
                    share = dr.select(inside, share * dr.exp(-sigma * si.t), share)
                on = on_diel & dr.all(dr.isfinite(share)) & (dr.max(share) > 0)
                way = si.spawn_ray(si.to_world(bs.wo))
                stays = on & ~(dr.dot(way.d, si.n) > 0) & (events + 1 < rounds)
                on &= stays | (dr.dot(way.d, si.n) > 0)
                nxt = mi.Ray3f(dr.select(on, way.o, nxt.o), dr.select(on, way.d, nxt.d))
                w = dr.select(on, share, w)
                sampled |= on
                within, events = dr.select(stays, index + 1, mi.UInt32(0)), dr.select(stays, events + 1, mi.UInt32(0))
            if self.through:
                step = float(a.medium.get("offset", 1e-4))
                inner = a.scene.ray_intersect(mi.Ray3f(si.p + d * step, d), through)
                left = through & inner.is_valid() & dr.eq(a.shape_index(inner), self.medium)
                sigma = a.medium["sigma"]
                sigma = mi.Color3f(*[float(s) for s in sigma]) if isinstance(sigma, (list, tuple)) else mi.Color3f(float(sigma))
                nxt = mi.Ray3f(dr.select(left, inner.p + d * step, nxt.o), dr.select(left, d, nxt.d))
                w = dr.select(left, dr.exp(-sigma * (inner.t + step)), w)
                sampled |= left
            beta = mi.Color3f(dr.select(sampled, beta * w, beta))
            o, d = mi.Point3f(nxt.o), mi.Vector3f(nxt.d)
            active = sampled & (inside | (depth < max_delta))
            depth = depth + dr.select(inside, mi.UInt32(0), mi.UInt32(1))
        if not slots:
            self._flush()
            return True
        dr.schedule(taken, *buffers.values())
        number = index_torch(taken + dr.zeros(mi.UInt32, lanes))
        if int(number.max()) > slots:
            return False
        self._flush()
        pixels = index_torch(pixel)
        for s in range(slots):                          # slot by slot: the first read point of every lane, then the second
            keep = torch.nonzero(number > s)[:, 0]
            if not len(keep):
                break
            at = keep + s * lanes
            whole = lambda name: buffers[name].torch()[at].long()
            three = lambda name: torch.stack([buffers[name + str(c)].torch()[at] for c in range(3)], -1).to(torch.float64)
            material = address = None
            if self.material is not None:
                material = (whole("group"), three("scale"))
            if self.address is not None:
                address = (whole("known").bool(), whole("patch"), whole("bin"),
                           torch.stack([buffers["q" + str(c)].torch()[at] for c in range(4)], -1).to(torch.float64))
            records.append((whole("surface"), three("point"), three("direction"), three("weight"), pixels[keep],
                            whole("medium").bool(), whole("prim"), material, address))
        return True

    def _batch_first(self, ray, pixel, gen, out, records, max_delta, lobe=None, first=0, coat=None):
        if self._loops(lobe, max_delta):
            return self._batch_loop(ray, pixel, gen, out, records, max_delta, lobe, first, coat)
        a = self.a
        ray = mi.Ray3f(ray)
        beta, active = mi.Color3f(1.), mi.Bool(True)
        count = mi.Bool(True)                   # an emitter met here is the camera's: no non-delta event came before
        ones = lambda count: torch.ones(count, 3, dtype=torch.float64, device="cuda")
        picks = self._light_samples(pixel, first)
        share = None                            # (lanes, density, origin, lanes that end after it) of a direction that shares
        for depth in range(max_delta + 1):      # the emitter's light with the next-event estimate at its origin
            si = a.scene.ray_intersect(ray, active)
            if self.environment:
                em = si.emitter(a.scene, active)
                seen = active & count & dr.neq(em, None)
            else:
                em = si.emitter(a.scene, active & si.is_valid())
                seen = active & count & si.is_valid() & dr.neq(em, None)
            self._sum(out["EMIT"], seen, beta * dr.select(seen, em.eval(si, seen), 0.), pixel)
            if share is not None:
                part, drawn, origin, ending = share
                met = active & part & dr.neq(em, None)
                if not self.environment:
                    met &= si.is_valid()
                at = dr.zeros(mi.Interaction3f, dr.width(pixel))
                at.p = origin
                other = a.scene.pdf_emitter_direction(at, mi.DirectionSample3f(a.scene, si, at), met)
                self._sum(out["L1"], met, beta * dr.select(met, em.eval(si, met), 0.) * self._share(drawn, other), pixel)
                active &= ~ending
                share = None
            index, ok = self._carrier_hit(si, active, ray.d)
            on_diel = ok & among(index, self.diel) if self.diel else mi.Bool(False)
            on_medium = ok & dr.eq(index, self.medium) if self.medium is not None else mi.Bool(False)
            surface = ok & ~on_diel & ~on_medium
            response = a.bind(si, surface)
            delta = getattr(response, "delta", None)
            seen = self.car.__dict__.get("_first_hit_responses") or {}
            self.car.__dict__["_first_hit_responses"] = dict(density=self._states_density(response),
                                                             depths=max(seen.get("depths", 0), depth + 1))
            mirror = surface & delta(surface) if delta is not None else mi.Bool(False)
            narrow = mi.Bool(False)
            if lobe is not None:
                narrow = surface & ~mirror & dr.neq(dr.gather(mi.UInt32, lobe, dr.minimum(index, len(a.specs)), surface), 0)
            shares = self.shared_light and (lobe is not None or coat is not None) and self._states_density(response)
            coated = mi.Bool(False)                 # read here; the drawn direction is followed for the emitters alone
            if shares and coat is not None and depth < max_delta:
                coated = self._coated(coat, index, surface & ~mirror & ~narrow)
            wi = dr.select(surface, si.wi, mi.Vector3f(0, 0, 1))
            # direct scattering at every hit that is not a delta event
            lit_at = surface & ~mirror
            sample = picks[0] if picks and not a.spots else None
            if sample is not None and depth:            # the stratified numbers at the first hit off ideal delta events
                sample = mi.Point2f(dr.select(count, sample, mi.Point2f(gen.next_float32(), gen.next_float32())))
            wl, value, lit, drawn = direct_light(a, si, gen, lit_at, sample=sample, density=True)
            towards = lit & (si.to_local(wl).z > 1e-7)
            if not shares:
                f = response.eval(wi, si.to_local(wl), towards)
            else:
                f, other = response.eval_pdf(wi, si.to_local(wl), towards)
                f = f * dr.select(narrow | coated, self._share(drawn, other), 1.)
            self._sum(out["L1"], lit, beta * value * f, pixel)
            # read records (records is None: a sample of the camera's own part alone)
            read = (lit_at & ~narrow) | on_medium
            through = on_medium if self.through else mi.Bool(False)
            go = mirror | narrow | on_diel | through
            toward = si.to_world(si.wi)
            address = self.address(index, si.p, toward, read) if self.address is not None and (records is not None or self.chains is not None) else None
            if self.chains is not None and address is not None:
                self._chain_light(si, wi, response, address, read & ~on_medium, gen.next_float32(), beta, out["L1"], pixel)
            # everything read below comes out of the one kernel that also holds the sums of _sum
            dr.schedule(go, on_medium, coated)
            mat = adr = None
            if records is not None:
                dr.schedule(index, si.p, toward, beta, si.prim_index)
                if address is not None:
                    known, patch, bins, q = address
                    adr = (known, patch, bins, *q)
                    dr.schedule(*adr)
                if self.material is not None:
                    group, scale = self.material(si, index, read)
                    mat = (dr.select(read, mi.Int32(group), -1), dr.select(read, mi.Color3f(scale), 1.))
                    dr.schedule(*mat)
            if records is None and self.medium is not None:
                keep = compact(on_medium)
                if dr.width(keep):
                    out["medium_first"].index_add_(0, index_torch(dr.gather(mi.UInt32, pixel, keep)), ones(dr.width(keep)))
            keep = compact(read) if records is not None else mi.UInt32()
            if dr.width(keep):
                idx, p, d, ww, px, med = gather_all(keep, index, si.p, toward, beta, pixel, on_medium)
                prim = index_torch(dr.gather(mi.UInt32, si.prim_index, keep))
                med = med.torch().bool()
                pix = index_torch(px)
                material = None if mat is None else (index_torch(dr.gather(mi.Int32, mat[0], keep)),
                                                     to_torch_rgb(dr.gather(mi.Color3f, mat[1], keep)))
                address = None
                if adr is not None:
                    known, patch, bins, *q = gather_all(keep, *adr)
                    address = (known.torch().bool(), index_torch(patch), index_torch(bins),
                               torch.stack([x.torch() for x in q], -1).to(torch.float64))
                records.append((index_torch(idx), to_torch3(p), to_torch3(d), to_torch_rgb(ww), pix, med, prim, material, address))
                if med.any():
                    out["medium_first"].index_add_(0, pix[med], ones(int(med.sum())))
            # physical continuation at delta events and narrow lobes
            if depth == max_delta or not dr.any(go | coated):
                keep = compact(go)
                if dr.width(keep):
                    out["open"].index_add_(0, index_torch(dr.gather(mi.UInt32, pixel, keep)), ones(dr.width(keep)))
                self._flush()
                return
            u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            if picks and depth == 0:
                u2 = picks[1]
            if delta is not None or lobe is not None or coat is not None:
                follow = mirror | narrow | coated
                wo, drawn, w, sampled = (response.sample_density if shares else response.sample)(wi, u1, u2, follow)
                sampled &= follow
                nxt = si.spawn_ray(si.to_world(wo))
            else:                                   # no surface continues by its response: nothing of it is recorded
                w, sampled, nxt = mi.Color3f(1.), mi.Bool(False), ray
            count = mirror | on_diel | through
            if shares:
                share = ((narrow | coated) & sampled, drawn, si.p, coated & sampled)
                dr.schedule(*share)
            if self.through:
                # straight through the medium to where the ray leaves it (as the ballistic term of the medium
                # operator: the next hit from just inside the boundary must be the boundary again)
                step = float(a.medium.get("offset", 1e-4))
                inner = a.scene.ray_intersect(mi.Ray3f(si.p + ray.d * step, ray.d), through)
                left = through & inner.is_valid() & dr.eq(a.shape_index(inner), self.medium)
                sigma = a.medium["sigma"]
                sigma = mi.Color3f(*[float(s) for s in sigma]) if isinstance(sigma, (list, tuple)) else mi.Color3f(float(sigma))
                nxt = mi.Ray3f(dr.select(left, inner.p + ray.d * step, nxt.o), dr.select(left, ray.d, nxt.d))
                w = dr.select(left, dr.exp(-sigma * (inner.t + step)), w)
                sampled |= left
            if self.diel:
                pe, we, bw, left = dielectric_walk(a, si, ray.d, gen, on_diel, mode=mi.TransportMode.Radiance, index=index)
                left &= on_diel
                nxt = mi.Ray3f(dr.select(left, pe + we * 1e-4, nxt.o), dr.select(left, we, nxt.d))
                w = dr.select(left, bw, w)
                sampled |= left
            beta = dr.select(sampled, beta * w, beta)
            ray, active = nxt, sampled
            dr.eval(ray, beta, active)

    def read(self, samples, field, where="x2", medium_only=False):
        """Sample means [res * res, 3] of a state read at the traced records: where = "x2" (W1 B(x2, -w_i), the H
        reading; medium_only restricts it to x2 on the medium boundary, the L2 reading of the medium's q) or "x1"
        (B(x1, w_o) at first hits on the medium boundary, whose camera-side response is the medium state itself)."""
        out = torch.zeros(self.pixels, 3, dtype=torch.float64, device="cuda")
        rec = samples["x1"] if where == "x1" else samples
        if rec["surface"] is None or not len(rec["surface"]):
            return out
        sel = rec["on_medium"] if (medium_only and where == "x2") else slice(None)
        prim = rec.get("prim")
        material = rec.get("material") if getattr(field, "reads_material", False) else None
        address = self._addresses(rec) if where != "x1" else None
        out.index_add_(0, rec["pixel"][sel], self._query(field, rec["surface"][sel], rec["point"][sel],
                                                         rec["direction"][sel], rec["weight"][sel],
                                                         None if prim is None else prim[sel],
                                                         None if material is None else (material[0][sel], material[1][sel]),
                                                         None if address is None else tuple(x[sel] for x in address)))
        return out / samples.get("count", self.spp)             # trace_first(reads=): fewer records than samples

    def render(self, fields=None, medium_q=None, readout="first", max_delta=8, min_lobe="bin", reads=None):
        """One pass that reads the named states as it goes: {buffer: [pixels, 3] float64 sample means}.
        readout="first" (default): EMIT, L1 and H_<name> = T B(y, w) at the first-hit read points, with the masks
        medium_first and open (max_delta, min_lobe, reads: see trace_first); medium_q, the medium's state q, adds
        the order n = 1 of the reads on the medium boundary to L1.
        readout="second": EMIT, L1, L2, H_<name> = W1 B(x2, -w_i) and the mask medium_first (fraction of samples
        whose first hit is the medium boundary, which this pass does not read); medium_q gives L2 at x2 on the
        medium boundary."""
        if readout not in ("first", "second"):
            raise ValueError(f"unknown readout {readout!r}")
        a, n = self.a, self.pixels
        fields = fields or {}
        if readout == "first":
            zeros = lambda: torch.zeros(n, 3, dtype=torch.float64, device="cuda")
            H = {f"H_{k}": zeros() for k in fields}
            first = zeros()                             # the medium's n = 1 at reads on its boundary

            def each(samples):
                for name, field in fields.items():
                    H[f"H_{name}"] += self.read(samples, field)
                if medium_q is not None and self.medium is not None:
                    first.add_(self.read(samples, medium_q, medium_only=True))

            out, _ = self._first_pass(max_delta, min_lobe, reads, each)
            out["L1"] = out["L1"] + first
            out.update(H)
            return out
        names = ["EMIT", "L1", "L2"] + [f"H_{k}" for k in fields] + ["medium_first"] + (["open"] if self.see_through else [])
        out = {k: torch.zeros(n, 3, dtype=torch.float64, device="cuda") for k in names}
        done = 0
        while done < self.spp:
            b = min(self.batch, self.spp - done)
            a.reseed(self.seed * 100003 + done + 13)
            ray, pixel = a.rays(self.seed * 7919 + done, b)
            gen = rng(dr.width(pixel), self.seed * 104729 + done + 1)
            self._batch(ray, pixel, gen, fields, medium_q, out)
            done += b
        return {k: v / self.spp for k, v in out.items()}

    def _batch(self, ray, pixel, gen, fields, medium_q, out, records=None):
        a = self.a
        w0, reached = mi.Color3f(1.), mi.Bool(True)     # what dielectric objects before x1 leave of the light (glass_through)
        if self.see_through:
            si, ray, w0, _, reached = self._past_glass(ray, gen, mi.Bool(True), out, pixel)
        else:
            si = a.scene.ray_intersect(ray)
        if self.environment:                            # a ray that leaves the scene sees the environment emitter
            em = si.emitter(a.scene)
            seen = dr.neq(em, None)
        else:
            em = si.emitter(a.scene, si.is_valid())
            seen = si.is_valid() & dr.neq(em, None)
        emit = dr.select(seen, em.eval(si, seen), 0.)
        if self.see_through:
            seen &= reached
            emit = w0 * emit
        keep = compact(seen)
        if dr.width(keep):
            e, px = gather_all(keep, emit, pixel)
            out["EMIT"].index_add_(0, index_torch(px), to_torch_rgb(e))
        index, ok = self._carrier_hit(si, reached, ray.d)
        if self.medium is not None and not self.walked:
            first_medium = ok & dr.eq(index, self.medium)
            keep = compact(first_medium)
            if dr.width(keep):
                px, p1, d1 = gather_all(keep, pixel, si.p, si.to_world(si.wi))
                out["medium_first"].index_add_(0, index_torch(px), torch.ones(dr.width(keep), 3, dtype=torch.float64,
                                                                                device="cuda"))
                if records is not None:
                    n1 = dr.width(keep)
                    records.append(("x1", torch.full((n1,), self.medium, dtype=torch.long, device="cuda"), to_torch3(p1),
                                    to_torch3(d1), to_torch_rgb(dr.gather(mi.Color3f, w0, keep)) if self.see_through else
                                    torch.ones(n1, 3, dtype=torch.float64, device="cuda"), index_torch(px)))
        x1 = self._surface(index, ok)
        response = a.bind(si, x1)
        wi1 = dr.select(x1, si.wi, mi.Vector3f(0, 0, 1))
        # L1: direct scattering at x1
        coats, known = self._coats(), self._states_density(response)
        both = self._coated(coats, index, x1) if coats is not None and known else None
        lit, value = self._light_drawn(si, response, wi1, gen, x1, both)
        self._add(out["L1"], lit, w0 * value if self.see_through else value, pixel)
        if known and self.see_through:
            self._light_through_glass(si, response, wi1, x1, w0, gen, out, pixel)
        # physical response sampled at x1
        u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
        wo, density, w1, sampled = (response.sample_density if known else response.sample)(wi1, u1, u2, x1)
        sampled &= x1
        if self.see_through:
            w1 = w0 * w1
        ray2 = si.spawn_ray(si.to_world(wo))
        walks = self.walked or (bool(self.diel) and not self.see_through)       # an excursion can be the response at x1 or x2
        if walks:
            d1 = ok & self._optical(index)
            rc, bw, cont = self._excursion_light(si, index, ray.d, gen, d1, w0, out["L1"], pixel)
            ray2 = mi.Ray3f(dr.select(cont, rc.o, ray2.o), dr.select(cont, rc.d, ray2.d))
            w1 = dr.select(cont, w0 * bw if self.see_through else bw, w1)
            sampled |= cont
        si2 = a.scene.ray_intersect(ray2, sampled)
        delta = getattr(response, "delta", None)
        if both is not None:                            # emitters that the sampled direction meets
            self._light_met(si, si2, w1, density, sampled & both, out["L1"], pixel)
        if delta is not None:                           # the light seen in a delta response at x1
            self._delta_light(si2, w1, sampled & delta(x1 if both is None else x1 & ~both), out["L1"], pixel)
        if self.see_through:                            # on to the first surface behind the objects, and the emitters seen through them
            outward = mi.Vector3f(ray2.d)
            si2, ray2, b2, passed, sampled = self._past_glass(ray2, gen, sampled, out, pixel)
            w1 = w1 * b2
            met = passed & sampled
            met &= dr.neq(si2.emitter(a.scene, met if self.environment else met & si2.is_valid()), None)
            share = self._shared_with_lights(si, outward, density, met & x1) if known else mi.Float(1.)
            self._delta_light(si2, w1 * share, met, out["L1"], pixel)
        index2, ok2 = self._carrier_hit(si2, sampled, ray2.d)
        x2 = self._surface(index2, ok2)
        response2 = a.bind(si2, x2)
        wi2 = dr.select(x2, si2.wi, mi.Vector3f(0, 0, 1))
        both2 = self._coated(coats, index2, x2) if coats is not None and self._states_density(response2) else None
        lit2, value2 = self._light_drawn(si2, response2, wi2, gen, x2, both2)
        self._add(out["L2"], lit2, w1 * value2, pixel)
        if both2 is not None:                           # emitters that a direction drawn from the response at x2 meets
            v1, v2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            wo2, density2, w2, ok3 = response2.sample_density(wi2, v1, v2, both2)
            ok3 &= both2
            self._light_met(si2, a.scene.ray_intersect(si2.spawn_ray(si2.to_world(wo2)), ok3), w1 * w2, density2, ok3, out["L2"], pixel)
        delta2 = getattr(response2, "delta", None)
        mirror2 = delta2(x2 if both2 is None else x2 & ~both2) if delta2 is not None else mi.Bool(False)
        if dr.any(mirror2):                             # the direct light a delta response at x2 sends to x1
            v1, v2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            wo2, _, w2, ok3 = response2.sample(wi2, v1, v2, mirror2)
            ok3 &= mirror2
            si3 = a.scene.ray_intersect(si2.spawn_ray(si2.to_world(wo2)), ok3)
            self._delta_light(si3, w1 * w2, ok3, out["L2"], pixel)
        if walks:
            self._excursion_light(si2, index2, ray2.d, gen, ok2 & self._optical(index2), w1, out["L2"], pixel)
        keep = compact(ok2)
        if not dr.width(keep):
            return
        idx2, p2, d2, ww, px, on_medium = gather_all(keep, index2, si2.p, si2.to_world(si2.wi), w1, pixel,
                                                     dr.eq(index2, self.medium if self.medium is not None else 1 << 30))
        surface2, point2, dir2 = index_torch(idx2), to_torch3(p2), to_torch3(d2)
        weight, pix = to_torch_rgb(ww), index_torch(px)
        prim2 = index_torch(dr.gather(mi.UInt32, si2.prim_index, keep))
        if records is not None:
            records.append(("x2", surface2, point2, dir2, weight, pix, on_medium.torch().bool(), prim2))
        for name, field in fields.items():
            out[f"H_{name}"].index_add_(0, pix, self._query(field, surface2, point2, dir2, weight, prim2))
        if medium_q is not None and self.medium is not None:
            sel = on_medium.torch().bool()
            if sel.any():
                out["L2"].index_add_(0, pix[sel], self._query(medium_q, surface2[sel], point2[sel], dir2[sel], weight[sel]))

    @staticmethod
    def _add(buffer, active, value, pixel):
        """buffer[pixel] += value over the active lanes with a finite value, at once."""
        keep = compact(active & dr.all(dr.isfinite(value)))
        if dr.width(keep):
            v, px = gather_all(keep, value, pixel)
            buffer.index_add_(0, index_torch(px), to_torch_rgb(v))

    def _sum(self, buffer, active, value, pixel):
        """The same sum as _add, taken inside the kernel that computes the value: one scatter per channel into a
        double-precision accumulator of the batch, so the lanes are not compacted and the value is not computed a
        second time for a gather. The buffer holds the sum only after _flush (the first-hit batch ends with it)."""
        ok = active & dr.all(dr.isfinite(value))
        if id(buffer) not in self._sums:
            self._sums[id(buffer)] = (buffer, [dr.zeros(mi.Float64, buffer.shape[0]) for _ in range(3)])
        acc = self._sums[id(buffer)][1]
        for c in range(3):
            dr.scatter_reduce(dr.ReduceOp.Add, acc[c], mi.Float64(dr.select(ok, value[c], 0.)), pixel, ok)

    def _flush(self):
        for buffer, acc in self._sums.values():
            buffer += torch.stack([x.torch() for x in acc], -1)
        self._sums = {}
