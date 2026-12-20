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

Medium boundaries: a first hit on the medium boundary is not read here (its camera-side response is the medium
kernel); those pixels are reported in ``medium_first``. At x2 on the medium boundary, H reads the state as on any
surface; L2 reads ``medium_q`` (the first-response state of the medium) when given, else it is zero.
"""

import drjit as dr
import mitsuba as mi
import torch

from ..physical.emission import direct_light
from ..physical.interop import compact, gather_all, index_torch, rng, to_torch3, to_torch_rgb
from ..physical.tracing import medium_spec_index

CHUNK = 1 << 20


class TransportCamera:
    def __init__(self, adapter, carrier, spp, seed, batch=4):
        self.a, self.car, self.spp, self.seed, self.batch = adapter, carrier, spp, seed, batch
        self.res = adapter.resolution
        self.medium = medium_spec_index(adapter)

    def _carrier_hit(self, si, active):
        a = self.a
        index = a.shape_index(si)
        ok = active & si.is_valid() & (index < len(a.specs)) & (si.wi.z > 1e-6)
        ok &= dr.eq(si.emitter(a.scene, si.is_valid()), None)
        return index, ok

    def _surface(self, index, ok):
        if self.medium is None:
            return ok
        return ok & dr.neq(index, self.medium)

    def _query(self, field, surface, point, w, weight):
        out = torch.zeros(len(surface), 3, dtype=torch.float64, device="cuda")
        for s in range(0, len(surface), CHUNK):
            sl = slice(s, s + CHUNK)
            patch, bins, q, _ = self.car.address(surface[sl], point[sl], w[sl])
            out[sl] = field.radiance(patch, bins, q).to(torch.float64) * weight[sl]
        return out

    def trace(self):
        """Camera-side pass without any state: EMIT, L1, L2 and medium_first buffers, plus the x2 query records
        (surface, point, direction toward x1, W1, pixel) that read() evaluates against any state. A state can then be
        read, or replaced, without repeating the camera-side computation."""
        a, n = self.a, self.res * self.res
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
        cat = lambda i: torch.cat([r[i] for r in records]) if records else None
        samples = dict(surface=cat(0), point=cat(1), direction=cat(2), weight=cat(3), pixel=cat(4), on_medium=cat(5))
        return {k: v / self.spp for k, v in out.items()}, samples

    def read(self, samples, field):
        """H buffer of one state from traced x2 records: [res * res, 3] sample means."""
        out = torch.zeros(self.res * self.res, 3, dtype=torch.float64, device="cuda")
        if samples["surface"] is not None and len(samples["surface"]):
            out.index_add_(0, samples["pixel"], self._query(field, samples["surface"], samples["point"],
                                                            samples["direction"], samples["weight"]))
        return out / self.spp

    def render(self, fields=None, medium_q=None):
        """Returns {buffer: [res * res, 3] float64 sample means}; buffers EMIT, L1, L2, H_<name> and the mask
        medium_first (fraction of samples whose first hit is the medium boundary)."""
        a, n = self.a, self.res * self.res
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
        em = si.emitter(a.scene, si.is_valid())
        seen = si.is_valid() & dr.neq(em, None)
        emit = dr.select(seen, em.eval(si, seen), 0.)
        keep = compact(seen)
        if dr.width(keep):
            e, px = gather_all(keep, emit, pixel)
            out["EMIT"].index_add_(0, index_torch(px), to_torch_rgb(e))
        index, ok = self._carrier_hit(si, mi.Bool(True))
        if self.medium is not None:
            first_medium = ok & dr.eq(index, self.medium)
            keep = compact(first_medium)
            if dr.width(keep):
                (px,) = gather_all(keep, pixel)
                out["medium_first"].index_add_(0, index_torch(px), torch.ones(dr.width(keep), 3, dtype=torch.float64,
                                                                                device="cuda"))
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
        si2 = a.scene.ray_intersect(si.spawn_ray(si.to_world(wo)), sampled)
        index2, ok2 = self._carrier_hit(si2, sampled)
        x2 = self._surface(index2, ok2)
        response2 = a.bind(si2, x2)
        wl2, value2, lit2 = direct_light(a, si2, gen, x2)
        f2 = response2.eval(dr.select(x2, si2.wi, mi.Vector3f(0, 0, 1)), si2.to_local(wl2), lit2 & (si2.to_local(wl2).z > 1e-7))
        self._add(out["L2"], lit2, w1 * value2 * f2, pixel)
        keep = compact(ok2)
        if not dr.width(keep):
            return
        idx2, p2, d2, ww, px, on_medium = gather_all(keep, index2, si2.p, si2.to_world(si2.wi), w1, pixel,
                                                     dr.eq(index2, self.medium if self.medium is not None else 1 << 30))
        surface2, point2, dir2 = index_torch(idx2), to_torch3(p2), to_torch3(d2)
        weight, pix = to_torch_rgb(ww), index_torch(px)
        if records is not None:
            records.append((surface2, point2, dir2, weight, pix, on_medium.torch().bool()))
        for name, field in fields.items():
            out[f"H_{name}"].index_add_(0, pix, self._query(field, surface2, point2, dir2, weight))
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
