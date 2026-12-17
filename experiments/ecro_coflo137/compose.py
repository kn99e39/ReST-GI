"""Finite scene transport with WL130 optical atoms and a shared functional response."""

import math

import numpy as np
import torch

from ports import DEVICE, DT, K, NB, O, Carrier, angular_mean_flux, tensor


def generator(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


class OpticalReceiver:
    """One optical exit stream feeds the WL130 terminal map and the functional port."""

    def __init__(self, carrier, placement, lights):
        self.carrier, self.placement, self.lights = carrier, placement, lights
        self.moments = carrier.zeros()
        self.maps = torch.zeros((O.NFAM, O.S8.NBIN, 3), dtype=DT, device=DEVICE)

    def put(self, family, order, position, direction, flux, tir=None, face=None):
        world = self.placement.rigid
        o, w = world.to_world_p(position), world.to_world_d(direction)
        room, u, v, t = O.room_hit_lights(o, w, self.lights)
        cell = O.S8.bin_index(room, u, v)
        keep = (cell >= 0) & (flux.abs().sum(1) > 0)
        self.maps[family].index_add_(0, cell[keep], flux[keep])
        x = o[keep] + t[keep, None] * w[keep]
        pid = self.carrier.room.locate(room[keep], x)
        self.carrier.deposit(self.moments, pid, x, -w[keep], flux[keep] / self.carrier.area[pid, None])


class D01:
    def __init__(self, fx, moved=False, rgb=(1., 1., 1.), res=64, light_shift=(0., 0., 0.)):
        light = O.S8.FIX_LIGHT
        lamps = [O.S8.light(np.asarray(light["pos"]) + light_shift, np.asarray(light["L"]) * rgb)]
        config = O.D.fixture_config(fx, moved=moved, lights=lamps)
        self.be = O.D.D01Backend(config, res=res)
        self.carrier = Carrier(self.be).bind_surface()
        self.res, self.pl, self.lights = res, self.be.pl, self.be.cfg["lights"]
        self.optical = O.make_K(self.pl, "learn")[0] if self.pl is not None else None
        self.external_domain = False

    def source(self, samples, seed):
        """Area-light cone NEE at uniform carrier points. Each lane contributes L cos / (n p_omega)."""
        c = self.carrier
        gen = generator(seed)
        pid = torch.arange(c.n, device=DEVICE).repeat_interleave(samples)
        uv = torch.rand((len(pid), 2), generator=gen, device=DEVICE, dtype=DT)
        x = c.surface(pid, *uv.T)
        result = c.zeros()
        for light in self.lights:
            w, weight = self.emitter_samples(light, pid, x, gen)
            c.deposit(result, pid, x, w, weight / samples)
        return result

    def emitter_samples(self, light, pid, x, gen):
        c = self.carrier
        centre = tensor(light["pos"])
        r = torch.rand((len(pid), 2), generator=gen, device=DEVICE, dtype=DT)
        w, omega = O.G.cone_sample(x, centre.expand_as(x), *r.T)
        cos = (c.room.PN[pid] * w).sum(1).clamp_min(0)
        visible = cos > 0
        if self.pl is not None:
            rigid = self.pl.rigid
            h, t, _ = self.pl.dom.enter(rigid.to_local_p(x), rigid.to_local_d(w))
            visible &= ~(h & (t < O.sphere_t(x, w, centre)))
        return w, (visible * cos * omega)[:, None] * tensor(light["L"])

    def source_at_nodes(self, patches, samples, seed):
        """Independent direct irradiance estimate at the response's nine spatial nodes."""
        carrier = self.carrier
        q = torch.linspace(0, 1, 3, dtype=DT, device=DEVICE)
        lo = tensor(carrier.room.chart.lo)[patches]
        hi = tensor(carrier.room.chart.hi)[patches]
        chart = carrier.room.chart
        knots = torch.cartesian_prod(q, q)
        t, b = tensor(chart.t)[patches], tensor(chart.b)[patches]
        local = lo[:, None] + (hi - lo)[:, None] * knots[None]
        nodes = tensor(chart.cen)[patches, None] + t[:, None] * local[..., :1] + b[:, None] * local[..., 1:]
        x = nodes.reshape(-1, 3).repeat_interleave(samples, 0)
        pid = patches.repeat_interleave(9 * samples)
        total = torch.zeros_like(x)
        gen = generator(seed)
        for light in self.lights:
            _, power = self.emitter_samples(light, pid, x, gen)
            total += power
        return total.reshape(len(patches), 9, samples, 3).mean(2)

    def relation(self, kappa, seed):
        """Consume untouched D01 relation endpoint samples and their receiver measure."""
        raw = self.be.trace_relation(kappa=kappa, seed=seed)
        keep = raw["hit"] >= 0
        if self.external_domain:
            o, d, p = [tensor(raw[key][keep]) for key in ("org", "w", "phit")]
            rigid = self.pl.rigid
            enters, t, _ = self.pl.dom.enter(rigid.to_local_p(o), rigid.to_local_d(d))
            distance = torch.linalg.vector_norm(p - o, dim=1)
            keep[keep.copy()] = (~(enters & (t < distance))).cpu().numpy()
        pid = np.flatnonzero(keep) // raw["K"]
        x = self.be.surface_point(pid, raw["ua"][keep], raw["ub"][keep])
        return (tensor(pid, torch.long), tensor(x), tensor(raw["w"][keep]),
                tensor(raw["hit"][keep], torch.long), tensor(raw["phit"][keep]),
                tensor(raw["cz"][keep] * (2 * np.pi / (NB * kappa))))

    def fly(self, outgoing, bank):
        recv, x, w, send, y, weights = bank
        c = self.carrier
        out = c.zeros()
        for start in range(0, len(recv), 32768):
            s = slice(start, start + 32768)
            light = c.sample(outgoing, send[s], y[s], -w[s])
            c.deposit(out, recv[s], x[s], w[s], light * weights[s, None])
        return out

    def gathered_atoms(self, outgoing, samples, gen):
        """Same boundary importance measure as WL130 BOUNCE, exact outgoing query at the hit."""
        pl, c = self.pl, self.carrier
        p, face = pl.ports.sample_boundary(samples, gen)
        n = pl.dom.normal(p, face)
        r = torch.rand((samples, 2), generator=gen, device=DEVICE, dtype=DT)
        direction = O.G.cosine_dir(n, *r.T)
        o, w = pl.rigid.to_world_p(p), pl.rigid.to_world_d(direction)
        hit, u, v, t = O.room_hit_lights(o, w, self.lights)
        keep = hit >= 0
        x = o[keep] + t[keep, None] * w[keep]
        pid = c.room.locate(hit[keep], x)
        L = c.sample(outgoing, pid, x, -w[keep])
        return p[keep], face[keep], -direction[keep], L * (math.pi * pl.ports.area / samples)

    def optical_flight(self, samples, seed, outgoing=None):
        assert self.pl is not None
        sink = OpticalReceiver(self.carrier, self.pl, self.lights)
        gen = generator(seed)
        ledger = O.K130.Ledger()
        for start in range(0, samples, 65536):
            count = min(65536, samples - start)
            if outgoing is None:
                light, = self.lights
                p, face, w, flux = O.S8.atoms(self.pl, light, count, gen)
            else:
                p, face, w, flux = self.gathered_atoms(outgoing, count, gen)
            ledger.add(O.K130.compose_atoms(self.pl, self.optical, sink, p, face, w, flux * (count / samples), gen))
        mass = sink.moments.reshape(self.carrier.n, -1, 3).sum(1)
        by_port = (mass * self.carrier.area[:, None]).sum(0)
        by_map = sink.maps.sum((0, 1))
        torch.testing.assert_close(by_port, by_map, rtol=1e-9, atol=1e-12)
        return sink.moments, sink.maps, ledger.report()

    def camera(self, spp, seed):
        """Trace the original primary walk and the original WL130A optical excursion."""
        res = self.res
        n = res * res * spp
        sampler = O.TD.Rng(seed * 1000003, n)
        ix = O.dr.arange(O.U, n) // spp
        px = O.mi.Point2f(O.F(ix % res) + sampler.next_1d(), O.F(ix // res) + sampler.next_1d()) / res
        ray, _ = self.be.ctx.sensor.sample_ray(0., .5, px, O.mi.Point2f(.5))
        rows = []
        O._walk(self.be.ctx, ray, sampler, 1, lambda _, rec: rows.append(rec))
        rec = rows[0]
        pixels = np.arange(n) // spp
        hit = rec["vert"] & (rec["pid"] >= 0)
        records = {"room": (tensor(pixels[hit], torch.long), tensor(rec["pid"][hit], torch.long),
                            tensor(rec["p"][hit]), -tensor(rec["d"][hit]), tensor(rec["thr"][hit]))}
        emit = torch.zeros((res * res, 3), device=DEVICE, dtype=DT)
        em = rec["em"]
        emit.index_add_(0, tensor(pixels[em], torch.long), tensor(rec["Le"][em]))
        dom = rec["dom"]
        if dom.any():
            rigid = self.pl.rigid
            p = rigid.to_local_p(tensor(rec["o"][dom]))
            d = rigid.to_local_d(tensor(rec["d"][dom]))
            if self.pl.dom.alpha == 0:
                exits, _, _ = O.CA.smooth_chain(self.pl, {"K": self.optical}, p, d)
            else:
                exits, _, _ = O.CA.rough_excursion(self.pl, self.optical, "K", p, d, generator(seed + 7))
            p, w, tag, sid, _, weights = exits.cat()
            if len(p):
                pos, w = rigid.to_world_p(p), rigid.to_world_d(w)
                face, u, v, t = O.room_hit_lights(pos, w, self.lights)
                pixel = tensor(pixels[dom], torch.long)[sid]
                for k, name in enumerate(O.EXIT_TAGS):
                    mask = (face >= 0) & (tag == k)
                    x = pos[mask] + t[mask, None] * w[mask]
                    pid = self.carrier.room.locate(face[mask], x)
                    records["camera_D_" + name] = (pixel[mask], pid, x, -w[mask], weights["K"][mask])
                # Emitter intersections have no room hit by definition of room_hit_lights.
                for light in self.lights:
                    t_light = O.sphere_t(pos, w, tensor(light["pos"]))
                    keep = (face < 0) & (t_light < t) & torch.isfinite(t_light)
                    emit.index_add_(0, pixel[keep], weights["K"][keep] * tensor(light["L"]))
        return records, emit.reshape(res, res, 3) / spp

    def image(self, records, output, spp):
        result = {}
        for name, (pixel, pid, p, w, weight) in records.items():
            val = self.carrier.sample(output, pid, p, w)
            img = torch.zeros((self.res**2, 3), device=DEVICE, dtype=DT)
            img.index_add_(0, pixel, val * weight)
            result[name] = img.reshape(self.res, self.res, 3) / spp
        return result

    def run(self, response, *, kappa, source_spp, atoms, spp, seed, view=None):
        """Orders describe source-to-room response sequences, with one optional terminal camera excursion."""
        rec, emit = (self if view is None else view).camera(spp, seed + 31)
        bank = self.relation(kappa, seed + 41)
        images, energy, optics = {"emitter": emit}, {}, {}

        def invoke(path, e):
            b = response(e)
            c = self.carrier
            in_flux = (e.reshape(c.n, NB * K, 3).sum(1) * c.area[:, None]).sum(0)
            energy[path] = dict(incident=in_flux.tolist(), outgoing=angular_mean_flux(b, c).tolist())
            images.update({f"{path}_{tag}": v for tag, v in self.image(rec, b, spp).items()})
            return b

        first = invoke("O", self.source(source_spp, seed))
        second = self.fly(first, bank)
        if self.pl is not None:
            dep, maps, optics["ODO"] = self.optical_flight(atoms, seed + 11, first)
            invoke("ODO", dep)
            del dep, maps
        del first
        b = invoke("OO", second)
        del second
        invoke("OOO", self.fly(b, bank))
        del b
        if self.pl is not None:
            e, maps, optics["DO"] = self.optical_flight(atoms, seed + 17)
            b = invoke("DO", e)
            del e, maps
            invoke("DOO", self.fly(b, bank))
        return images, energy, optics
