"""WL134 forward-map compaction. The stochastic rough path uses the original loop."""

import torch

from baseline import O


class ResidualLedger(O.K.Ledger):
    def __init__(self, reference, fraction):
        self.__dict__.update(reference.__dict__)
        self.fraction = fraction
        self.omitted = torch.zeros_like(self.input)
        self.omitted_by_order = torch.zeros((64, 3), dtype=self.input.dtype, device=self.input.device)
        self.removed_by_order = [0] * 64

    @property
    def future_bound(self):
        # FP32 response decode uses a subtraction and two products on [0,1].
        # This roundoff allowance also covers the much smaller FP64 path products.
        return self.omitted * ((1 + 4 * 2 ** -24) ** 64)

    def report(self):
        result = super().report()
        residual = self.input - self.exit.sum(0) - self.absorbed - self.masked - self.lost - self.trapped - self.omitted
        result.update(closure_rel=float(residual.sum().abs() / self.input.sum().abs().clamp_min(1e-300)),
                      closure_rel_rgb=(residual.abs() / self.input.abs().clamp_min(1e-300)).tolist(),
                      omitted=self.omitted.tolist(), omitted_by_order=self.omitted_by_order.tolist(),
                      removed_by_order=self.removed_by_order, future_exit_bound=self.future_bound.tolist())
        return result


def emit(sink, order, ids, p, d, flux, face, tir=None, audit=None):
    family = 0 if order == 0 else O.K.A.fam_of_k(order - 1)
    group = 0 if order == 0 else O.K.ord_group(order - 1)
    sink.put(family, group, p, d, flux, tir, face=face)
    if audit is not None:
        audit(order, ids, p, d, flux, tir)


def initial(pl, response, gen, p, f, d, flux):
    led = O.K.Ledger()
    led.input = flux.sum(0)
    n = pl.dom.normal(p, f)
    wr, r, wt, t, _ = response.interact(d, n, False, gen)
    led.masked = (flux * (1 - r - t)[:, None]).sum(0)
    ex = flux * r[:, None]
    led.exit[0] += ex.sum(0)
    return led, wr, wt, ex, flux * t[:, None]


def compose(pl, response, sink, p, face, direction, flux, gen, ord_max=64, entry=True, *, audit=None, stats=None,
            fraction=None):
    if pl.dom.alpha != 0:
        return O.K.compose_atoms(pl, response, sink, p, face, direction, flux, gen, ord_max, entry)
    dom = pl.dom
    led, reflected, direction, exterior, tau = initial(pl, response, gen, p, face, direction, flux)
    floor = None
    if fraction is not None:
        led = ResidualLedger(led, fraction)
        floor = flux * fraction
    ids = torch.arange(len(p), device=p.device) if audit is not None else None
    emit(sink, 0, ids, p, reflected, exterior, face, audit=audit)
    had_tir = torch.zeros(len(p), dtype=torch.bool, device=p.device)
    for step in range(ord_max):
        live = tau.max(1).values > 0
        if floor is not None:
            drop = live & (tau <= floor).all(1)
            removed = tau[drop].sum(0)
            led.omitted += removed
            led.omitted_by_order[step] = removed
            if stats is not None:
                led.removed_by_order[step] = int(drop.sum())
            live = live & ~drop
        before = len(p)
        if not bool(live.all()):
            p, direction, tau, had_tir = (x[live] for x in (p, direction, tau, had_tir))
            if ids is not None:
                ids = ids[live]
            if floor is not None:
                floor = floor[live]
        if stats is not None:
            stats.append((before, len(p)))
        if not len(p):
            led.orders = max(1, step)
            break
        led.orders = step + 1
        dist, face = dom.leave(p, direction)
        valid = torch.isfinite(dist)
        if not bool(valid.all()):
            led.lost += tau[~valid].sum(0)
            p, direction, dist, face, tau, had_tir = (x[valid] for x in (p, direction, dist, face, tau, had_tir))
            if ids is not None:
                ids = ids[valid]
            if floor is not None:
                floor = floor[valid]
        if not len(p):
            break
        attenuation = torch.exp(-dom.sigma_a[None, :] * dist[:, None])
        led.absorbed += (tau * (1 - attenuation)).sum(0)
        tau = tau * attenuation
        p = p + dist[:, None] * direction
        wr, r, wt, t, tir = response.interact(direction, dom.normal(p, face), True, gen)
        ex = tau * t[:, None]
        emit(sink, step + 1, ids, p, wt, ex, face, had_tir, audit)
        led.exit[step + 1] += ex.sum(0)
        led.masked += (tau * (1 - r - t)[:, None]).sum(0)
        had_tir = had_tir | tir
        direction, tau = wr, tau * r[:, None]
    led.trapped = tau.sum(0)
    return led
