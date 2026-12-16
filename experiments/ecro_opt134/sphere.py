"""Intrinsic smooth-sphere continuation in the current query's local incidence plane."""

from typing import NamedTuple

import torch

from active import ResidualLedger, emit, initial
from baseline import O


class Chord(NamedTuple):
    first: torch.Tensor
    normal: torch.Tensor
    tangent: torch.Tensor
    face: torch.Tensor
    distance: torch.Tensor
    cosine: torch.Tensor
    sine: torch.Tensor
    tir: torch.Tensor
    out_normal: torch.Tensor
    out_tangent: torch.Tensor

    def select(self, mask):
        return Chord(*(value[mask] for value in self))

    def at(self, step, a, b, radius, centre):
        n = a[:, None] * self.normal + b[:, None] * self.tangent
        tangent = a[:, None] * self.tangent - b[:, None] * self.normal
        p = self.first if step == 0 else centre + radius * n
        d = self.out_normal[:, None] * n + self.out_tangent[:, None] * tangent
        return p, d


def supported(dom):
    return type(dom) is O.O.Domain and dom.alpha == 0 and len(dom.cons) == 1 and dom.cons[0][0] == "ball"


def chord(dom, p, direction, *, interior=None, response=None, generator=None, known_distance=None):
    """Compile the angular recurrence from the actual first interior incidence."""
    dist, face = dom.leave(p, direction) if known_distance is None else known_distance
    p1 = p + dist[:, None] * direction
    n = dom.normal(p1, face)
    c = O.O.dot(direction, n).clamp(0, 1)
    perpendicular = direction - c[:, None] * n
    s = torch.linalg.vector_norm(perpendicular, dim=1)
    tangent = torch.where((s > 1e-12)[:, None], perpendicular / s.clamp_min(1e-30)[:, None], O.O.onb(n)[0])
    # Protect the finite-root and TIR decision surfaces from changing classification through arithmetic reassociation.
    critical = (1 - 1 / dom.ior ** 2) ** 0.5
    if not bool((torch.isfinite(dist) & ((c - critical).abs() > 1e-11)).all()):
        return None, None
    if interior is None:
        if response is None:
            _, _, mirror, transmitted, _, tir = O.RS.prior(direction, n, True, dom.ior)
            interior = mirror, None, transmitted, None, tir
        else:
            interior = response.interact(direction, n, True, generator)
    _, _, out, _, tir = interior
    phase_cos, phase_sin = 1 - 2 * c.square(), 2 * c * s
    return Chord(p1, n, tangent, face, dist, phase_cos, phase_sin, tir,
                 O.O.dot(out, n), O.O.dot(out, tangent)), interior


def net_identity(net):
    return tuple((id(p), p._version, p.device, p.dtype) for p in (*net.parameters(), *net.buffers()))


class CompiledSphere:
    """Small object-local operator. A new entrance gets a new circle and phase."""

    def __init__(self, dom, net, fraction=None):
        if not supported(dom) or net.rough or net.training:
            raise ValueError("This compiled operator requires the frozen smooth sphere.")
        self.domain_key, self.net, self.identity = dom.ident(), net, net_identity(net)
        self.centre, self.radius = dom.cons[0][1:]
        self.fraction = fraction
        self.fallback_rows = 0

    def matches(self, dom, net):
        return supported(dom) and dom.ident() == self.domain_key and net is self.net and net_identity(net) == self.identity

    def __call__(self, pl, response, sink, p, f, d, flux, gen, ord_max=64, entry=True, *, audit=None, stats=None):
        if not self.matches(pl.dom, response.net):
            raise ValueError("Stale intrinsic sphere operator.")
        dom = pl.dom
        led, reflected, inside, ex, tau = initial(pl, response, gen, p, f, d, flux)
        path, interior = chord(dom, p, inside, response=response, generator=gen)
        if path is None:
            self.fallback_rows += len(p)
            from active import compose
            return compose(pl, response, sink, p, f, d, flux, gen, ord_max, entry, audit=audit, stats=stats,
                           fraction=self.fraction)
        ids = torch.arange(len(p), device=p.device) if audit is not None else None
        emit(sink, 0, ids, p, reflected, ex, f, audit=audit)
        _, r, _, t, tir = interior
        attenuation = torch.exp(-dom.sigma_a[None, :] * path.distance[:, None])
        absorb, mask = 1 - attenuation, 1 - r - t
        a, b = torch.ones_like(r), torch.zeros_like(r)
        no_tir = torch.zeros_like(tir)
        floor = None
        if self.fraction is not None:
            led = ResidualLedger(led, self.fraction)
            floor = flux * self.fraction
        for step in range(ord_max):
            if floor is not None:
                drop = (tau <= floor).all(1) & (tau.max(1).values > 0)
                lost = tau[drop].sum(0)
                led.omitted += lost
                led.omitted_by_order[step] = lost
                if stats is not None:
                    led.removed_by_order[step] = int(drop.sum())
                live = ~drop
                if not bool(live.all()):
                    path = path.select(live)
                    a, b, tau, floor, r, t, tir, no_tir, attenuation, absorb, mask = (
                        x[live] for x in (a, b, tau, floor, r, t, tir, no_tir, attenuation, absorb, mask))
                    if ids is not None:
                        ids = ids[live]
            if not len(tau):
                break
            led.orders = step + 1
            if stats is not None:
                stats.append((len(tau), len(tau)))
            led.absorbed += (tau * absorb).sum(0)
            tau = tau * attenuation
            exit_p, exit_d = path.at(step, a, b, self.radius, self.centre)
            ex = tau * t[:, None]
            emit(sink, step + 1, ids, exit_p, exit_d, ex, path.face, no_tir if step == 0 else tir, audit)
            led.exit[step + 1] += ex.sum(0)
            led.masked += (tau * mask[:, None]).sum(0)
            tau = tau * r[:, None]
            if not bool((tau.max(1).values > 0).any()):
                break
            a, b = a * path.cosine - b * path.sine, b * path.cosine + a * path.sine
        led.trapped = tau.sum(0)
        return led
