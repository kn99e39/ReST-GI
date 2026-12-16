"""Order-resolved equivariant interpolation of the frozen smooth sphere response."""

import time

import torch

from active import emit
from baseline import O
from sphere import CompiledSphere, chord


class FunctionalSphere(CompiledSphere):
    """Interpolate normalized branch weights and reconstruct each sharp exit analytically."""

    intervals = 1024

    def __init__(self, dom, net):
        super().__init__(dom, net)
        device = self.centre.device
        O.sync()
        start = time.perf_counter()
        x = torch.linspace(0, 1, self.intervals + 1, dtype=self.centre.dtype, device=device).square()
        inside = (1 - (1 - x.square()) / dom.ior ** 2).sqrt()
        tir = x == 0
        ext = net.eval_fixed(O.RS.features(x, torch.ones_like(x), inside, torch.zeros_like(tir)))
        intr = net.eval_fixed(O.RS.features(inside, -torch.ones_like(x), x, tir))
        r0, t0, _ = O.RS.decode_out(ext, torch.zeros_like(tir), False)
        r, t, _ = O.RS.decode_out(intr, tir, False)
        r0, t0, r, t = (v.double() for v in (r0, t0, r, t))
        attenuation = torch.exp(-2 * self.radius * inside[:, None] * dom.sigma_a[None, :])
        tau = t0[:, None].expand(-1, 3)
        rows = []
        for _ in range(64):
            absorption = tau * (1 - attenuation)
            tau = tau * attenuation
            rows.append(torch.cat((tau * t[:, None], absorption, tau * (1 - r - t)[:, None]), dim=1))
            tau = tau * r[:, None]
        O.sync()
        self.target_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        self.entry = torch.stack((r0, 1 - r0 - t0), dim=1).contiguous()
        self.weights = torch.stack(rows).contiguous()
        self.tail = tau.contiguous()
        O.sync()
        self.fit_ms = (time.perf_counter() - start) * 1000

    @property
    def bytes(self):
        return self.entry.nbytes + self.weights.nbytes + self.tail.nbytes

    def __call__(self, pl, response, sink, p, f, d, flux, gen, ord_max=64, entry=True, *, audit=None, stats=None):
        if not self.matches(pl.dom, response.net):
            raise ValueError("Stale functional sphere operator.")
        if ord_max != 64:
            raise ValueError("The frozen fitted profile is the finite 64-order operator.")
        dom = pl.dom
        n = dom.normal(p, f)
        _, cos, reflected, inside, _, _ = O.RS.prior(d, n, False, dom.ior)
        path, _ = chord(dom, p, inside)
        if path is None:
            self.fallback_rows += len(p)
            from active import compose
            return compose(pl, response, sink, p, f, d, flux, gen, ord_max, entry, audit=audit, stats=stats)
        alpha = cos.sqrt() * self.intervals
        lo = alpha.long().clamp(max=self.intervals - 1)
        weight = (alpha - lo)[:, None]

        def lookup(table):
            return torch.lerp(table[lo], table[lo + 1], weight)

        led = O.K.Ledger()
        led.input = flux.sum(0)
        entry_values = lookup(self.entry)
        exterior = flux * entry_values[:, 0:1]
        led.exit[0] += exterior.sum(0)
        led.masked += (flux * entry_values[:, 1:2]).sum(0)
        ids = torch.arange(len(p), device=p.device) if audit is not None else None
        emit(sink, 0, ids, p, reflected, exterior, f, audit=audit)
        a, b = torch.ones_like(cos), torch.zeros_like(cos)
        no_tir = torch.zeros_like(path.tir)
        for step in range(ord_max):
            if stats is not None:
                stats.append((len(p), len(p)))
            coefficients = lookup(self.weights[step])
            ex = flux * coefficients[:, :3]
            led.absorbed += (flux * coefficients[:, 3:6]).sum(0)
            led.masked += (flux * coefficients[:, 6:]).sum(0)
            led.exit[step + 1] += ex.sum(0)
            exit_p, exit_d = path.at(step, a, b, self.radius, self.centre)
            emit(sink, step + 1, ids, exit_p, exit_d, ex, path.face, no_tir if step == 0 else path.tir, audit)
            a, b = a * path.cosine - b * path.sine, b * path.cosine + a * path.sine
        led.orders = ord_max
        led.trapped = (lookup(self.tail) * flux).sum(0)
        return led
