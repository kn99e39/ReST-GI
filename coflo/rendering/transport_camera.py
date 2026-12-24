"""Camera readout of the camera-independent transport state (manuscript Eqs. 3 and 18).

For every camera sample, with x1 the first hit and x2 the hit of a direction sampled from the physical response at
x1 (throughput W1 = f cos / pdf):

  EMIT  radiance of an emitter seen directly
  L1    q(x1, w_o): next-event estimate of the direct scattering at x1                    (n = 1)
  L2    W1 q(x2, -w_i): next-event estimate of the direct scattering at x2                 (n = 2)
  H     W1 B(x2, -w_i): the remaining outgoing state queried at x2                          (n >= 3)

The state B is any field with radiance(patch, bin, q); several named fields can be read in one pass (H_<name>).
trace() runs the camera-side computation once and keeps the x2 query records; read() then evaluates any state
against them, so states can be read one at a time (or replaced) without repeating the camera-side work.
Camera-side computation is physical: visibility, the response sampled at x1, and next-event estimates at x1 and
x2. Higher orders come only from the queried state.

Medium boundaries: render() does not read first hits on the medium boundary; those pixels are reported in
``medium_first``. With trace() / read(), a first hit on the medium boundary reads the outgoing states there directly
(read(..., where="x1"): q gives n = 1, the Single-flight state n = 2, the Global states n >= 3), because the medium's
outgoing state already is its camera-side response. At x2 on the medium boundary, H reads the state as on any
surface; L2 reads the medium's q (render(): ``medium_q``; read(..., medium_only=True)).

Dielectric domains (adapter.dielectric): the camera-side response at a dielectric boundary is the physical excursion
through it (coflo.physical.tracing.dielectric_walk, radiance mode), one interaction as on the light side. At x1 the
excursion's continuation is the camera path to x2 (W1 = excursion weight); a continuation that reaches an emitter is
direct light at x1 (L1), since a smooth dielectric admits no next-event estimate. At x2 on a dielectric boundary, H reads
the state there as on any surface, and the excursion's continuation to an emitter is L2.

medium_excursion=True treats the medium in the same way: the camera-side response at its boundary is the physical walk
through it (coflo.physical.tracing.medium_walk; with isotropic scattering and equal indices the walk is its own
adjoint). First hits on the medium then show the scene behind the excursion instead of the lattice state of the
boundary, whose node spacing blurs detail of the object finer than its patches; no "x1" records are made.
"""

import drjit as dr
import mitsuba as mi
import torch

from ..physical.emission import direct_light
from ..physical.interop import compact, gather_all, index_torch, rng, to_torch3, to_torch_rgb
from ..physical.tracing import among, dielectric_specs, dielectric_walk, facing, medium_spec_index, medium_walk

CHUNK = 1 << 20


def pixel_count(resolution):
    """Pixels of a film: resolution is the edge of a square film or (width, height)."""
    if isinstance(resolution, (tuple, list)):
        return int(resolution[0]) * int(resolution[1])
    return int(resolution) * int(resolution)


class TransportCamera:
    """Buffers are [pixels, 3] in the adapter's pixel order (row-major: pixel = y * width + x)."""

    def __init__(self, adapter, carrier, spp, seed, batch=4, medium_excursion=False, connect=False):
        """connect: excursions through the walked medium and through rough dielectrics find the emitters by connections
        from every event inside them instead of by chance (same mean, far less noise at small emitters)."""
        self.a, self.car, self.spp, self.seed, self.batch = adapter, carrier, spp, seed, batch
        self.res = adapter.resolution
        self.pixels = pixel_count(adapter.resolution)
        self.medium = medium_spec_index(adapter)
        self.diel = dielectric_specs(adapter)
        self.walked = medium_excursion and self.medium is not None
        rough = [d.get("alpha", 0.) for d in (getattr(adapter, "dielectrics", None) or [])]
        self.connect_glass = connect and bool(rough) and min(rough) > 0
        self.connect_medium = connect and self.walked and self.a.medium.get("boundary") is adapter.scene
        if connect and self.walked and not self.connect_medium:
            raise ValueError("connect needs a medium that is walked in the adapter's own scene")
        self.environment = adapter.scene.environment() is not None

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
        if self.diel:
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

    def _query(self, field, surface, point, w, weight, prim=None):
        out = torch.zeros(len(surface), 3, dtype=torch.float64, device="cuda")
        for s in range(0, len(surface), CHUNK):
            sl = slice(s, s + CHUNK)
            patch, bins, q, _ = self.car.address(surface[sl], point[sl], w[sl], None if prim is None else prim[sl])
            out[sl] = field.radiance(patch, bins, q).to(torch.float64) * weight[sl]
        return out

    def trace(self):
        """Camera-side pass without any state: EMIT, L1, L2 and medium_first buffers, plus the x2 query records
        (surface, point, direction toward x1, W1, pixel) that read() evaluates against any state. A state can then be
        read, or replaced, without repeating the camera-side computation."""
        a, n = self.a, self.pixels
        out = {k: torch.zeros(n, 3, dtype=torch.float64, device="cuda") for k in ("EMIT", "L1", "L2", "medium_first")}
        records = []
        done = 0
        while done < self.spp:
            b = min(self.batch, self.spp - done)
            a.reseed(self.seed * 100003 + done + 13)
            ray, pixel = a.rays(self.seed * 7919 + done, b)
            gen = rng(dr.width(pixel), self.seed * 104729 + done + 1)
            self._batch(ray, pixel, gen, {}, None, out, records)
            done += b
        x2 = [r[1:] for r in records if r[0] == "x2"]
        x1 = [r[1:] for r in records if r[0] == "x1"]
        cat = lambda rows, i: torch.cat([r[i] for r in rows]) if rows else None
        samples = dict(surface=cat(x2, 0), point=cat(x2, 1), direction=cat(x2, 2), weight=cat(x2, 3), pixel=cat(x2, 4),
                       on_medium=cat(x2, 5), prim=cat(x2, 6))
        samples["x1"] = dict(surface=cat(x1, 0), point=cat(x1, 1), direction=cat(x1, 2), weight=cat(x1, 3),
                             pixel=cat(x1, 4))
        return {k: v / self.spp for k, v in out.items()}, samples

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
        out.index_add_(0, rec["pixel"][sel], self._query(field, rec["surface"][sel], rec["point"][sel],
                                                         rec["direction"][sel], rec["weight"][sel],
                                                         None if prim is None else prim[sel]))
        return out / self.spp

    def render(self, fields=None, medium_q=None):
        """Returns {buffer: [res * res, 3] float64 sample means}; buffers EMIT, L1, L2, H_<name> and the mask
        medium_first (fraction of samples whose first hit is the medium boundary)."""
        a, n = self.a, self.pixels
        fields = fields or {}
        names = ["EMIT", "L1", "L2"] + [f"H_{k}" for k in fields] + ["medium_first"]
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
        si = a.scene.ray_intersect(ray)
        if self.environment:                            # a ray that leaves the scene sees the environment emitter
            em = si.emitter(a.scene)
            seen = dr.neq(em, None)
        else:
            em = si.emitter(a.scene, si.is_valid())
            seen = si.is_valid() & dr.neq(em, None)
        emit = dr.select(seen, em.eval(si, seen), 0.)
        keep = compact(seen)
        if dr.width(keep):
            e, px = gather_all(keep, emit, pixel)
            out["EMIT"].index_add_(0, index_torch(px), to_torch_rgb(e))
        index, ok = self._carrier_hit(si, mi.Bool(True), ray.d)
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
                                    to_torch3(d1), torch.ones(n1, 3, dtype=torch.float64, device="cuda"), index_torch(px)))
        x1 = self._surface(index, ok)
        response = a.bind(si, x1)
        wi1 = dr.select(x1, si.wi, mi.Vector3f(0, 0, 1))
        # L1: direct scattering at x1
        wl, value, lit = direct_light(a, si, gen, x1)
        f = response.eval(wi1, si.to_local(wl), lit & (si.to_local(wl).z > 1e-7))
        self._add(out["L1"], lit, value * f, pixel)
        # physical response sampled at x1
        u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
        wo, _, w1, sampled = response.sample(wi1, u1, u2, x1)
        sampled &= x1
        ray2 = si.spawn_ray(si.to_world(wo))
        if self.diel or self.walked:
            d1 = ok & self._optical(index)
            rc, bw, cont = self._excursion_light(si, index, ray.d, gen, d1, mi.Color3f(1.), out["L1"], pixel)
            ray2 = mi.Ray3f(dr.select(cont, rc.o, ray2.o), dr.select(cont, rc.d, ray2.d))
            w1 = dr.select(cont, bw, w1)
            sampled |= cont
        si2 = a.scene.ray_intersect(ray2, sampled)
        index2, ok2 = self._carrier_hit(si2, sampled, ray2.d)
        x2 = self._surface(index2, ok2)
        response2 = a.bind(si2, x2)
        wl2, value2, lit2 = direct_light(a, si2, gen, x2)
        f2 = response2.eval(dr.select(x2, si2.wi, mi.Vector3f(0, 0, 1)), si2.to_local(wl2), lit2 & (si2.to_local(wl2).z > 1e-7))
        self._add(out["L2"], lit2, w1 * value2 * f2, pixel)
        if self.diel or self.walked:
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
        keep = compact(active & dr.all(dr.isfinite(value)))
        if dr.width(keep):
            v, px = gather_all(keep, value, pixel)
            buffer.index_add_(0, index_torch(px), to_torch_rgb(v))
