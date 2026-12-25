"""Source-side dielectric boundary flux propagation."""

import torch

from .ledger import FluxLedger
from .state import BoundaryAtoms, ExitBatch


def propagate_atoms(domain, response, incident, generator, on_exit, *, max_internal_hits=64, roulette=None, rest=0.):
    """Propagate boundary flux and deliver each exit batch to on_exit.

    roulette: None follows every atom through max_internal_hits interior incidences; every exit batch then has one
    row per incident atom, in the incident order. A value in (0, 1] ends atoms early without bias
    (_propagate_roulette): the batches then hold only the atoms still under way.
    rest: with roulette, the propagation ends when the flux still inside is below this share of the incident flux; the
    ledger reports what is left as trapped. The last atoms under way carry next to nothing, and every further incidence
    costs its kernel launches whatever their number."""
    if roulette is not None:
        return _propagate_roulette(domain, response, incident, generator, on_exit, max_internal_hits, roulette, rest)
    if rest:
        raise ValueError('rest needs roulette')
    dom = domain
    Pb, f, d_in, flux = incident.position, incident.face, incident.direction, incident.flux
    if max_internal_hits < 0:
        raise ValueError('max_internal_hits must be nonnegative')
    led = FluxLedger(flux, max_internal_hits)
    led.input = flux.sum(0)
    n0 = dom.normal(Pb, f, d_in)
    w_r, wt_r, w_t, wt_t, _ = response.interact(d_in, n0, False, generator)
    ex = flux * wt_r[:, None]
    on_exit(ExitBatch(BoundaryAtoms(Pb, f, w_r, ex), 0))
    led.exit[0] += ex.sum(0)
    led.masked += (flux * (1 - wt_r - wt_t)[:, None]).sum(0)
    tau = flux * wt_t[:, None]
    Pc, D = Pb, w_t
    ntir = torch.zeros(Pb.shape[0], dtype=torch.long, device=flux.device)
    act = tau.max(1).values > 0
    smooth = dom.alpha == 0
    k = -1
    for k in range(max_internal_hits):
        t, f2 = dom.leave(Pc, D)                                       # C_int: one flight to the next interior incidence
        ok = act & torch.isfinite(t)
        led.lost += torch.where((act & ~ok)[:, None], tau, torch.zeros_like(tau)).sum(0)
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        led.absorbed += torch.where(ok[:, None], tau * (1 - att), torch.zeros_like(tau)).sum(0)
        tau = torch.where(ok[:, None], tau * att, torch.zeros_like(tau))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2, D)
        w_rf, wt_rf, w_tr, wt_tr, tir = response.interact(D, n2, True, generator)       # K at the interior side
        ex = torch.where(ok[:, None], tau * wt_tr[:, None], torch.zeros_like(tau))
        on_exit(ExitBatch(BoundaryAtoms(P2, f2, w_tr, ex), k + 1, (ntir >= 1) if smooth else None))
        led.exit[1 + k] += ex.sum(0)
        led.masked += torch.where(ok[:, None], tau * (1 - wt_rf - wt_tr)[:, None], torch.zeros_like(tau)).sum(0)
        ntir = ntir + (ok & tir).long()
        tau = torch.where(ok[:, None], tau * wt_rf[:, None], torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau.max(1).values > 0)
        if not bool(act.any()):
            break
    led.trapped = tau.sum(0)
    led.orders = k + 1
    return led


def _propagate_roulette(dom, response, incident, generator, on_exit, max_internal_hits, roulette, rest=0.):
    """propagate_atoms with an unbiased early end: after an interior reflection, an atom whose flux has fallen below
    roulette x its entry flux goes on with probability flux / (roulette x entry flux) and then carries
    flux / probability. Atoms that carry nothing leave the batch, so the work follows the atoms under way. The
    ledger's ``roulette`` row holds the flux ended less the flux gained (zero in expectation)."""
    Pb, f, d_in, flux = incident.position, incident.face, incident.direction, incident.flux
    if max_internal_hits < 0:
        raise ValueError('max_internal_hits must be nonnegative')
    if not 0 < roulette <= 1:
        raise ValueError('roulette must be in (0, 1]')
    led = FluxLedger(flux, max_internal_hits)
    led.input = flux.sum(0)
    w_r, wt_r, w_t, wt_t, _ = response.interact(d_in, dom.normal(Pb, f, d_in), False, generator)
    ex = flux * wt_r[:, None]
    on_exit(ExitBatch(BoundaryAtoms(Pb, f, w_r, ex), 0))
    led.exit[0] += ex.sum(0)
    led.masked += (flux * (1 - wt_r - wt_t)[:, None]).sum(0)
    tau = flux * wt_t[:, None]
    smooth = dom.alpha == 0
    live = tau.max(1).values > 0
    Pc, D, tau, entry = Pb[live], w_t[live], tau[live], flux[live].max(1).values
    index = torch.nonzero(live)[:, 0]
    ntir = torch.zeros(len(tau), dtype=torch.long, device=flux.device)
    orders, least = 0, rest * float(led.input.sum())
    for k in range(max_internal_hits):
        if not len(tau) or (rest and float(tau.sum()) < least):
            break
        orders = k + 1
        t, f2 = dom.leave(Pc, D)                                       # C_int: one flight to the next interior incidence
        ok = torch.isfinite(t)
        if not bool(ok.all()):
            led.lost += tau[~ok].sum(0)
            Pc, D, tau, entry, ntir, t, f2, index = Pc[ok], D[ok], tau[ok], entry[ok], ntir[ok], t[ok], f2[ok], index[ok]
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        led.absorbed += (tau * (1 - att)).sum(0)
        tau = tau * att
        P2 = Pc + t[:, None] * D
        w_rf, wt_rf, w_tr, wt_tr, tir = response.interact(D, dom.normal(P2, f2, D), True, generator)   # K at the interior side
        ex = tau * wt_tr[:, None]
        on_exit(ExitBatch(BoundaryAtoms(P2, f2, w_tr, ex), k + 1, (ntir >= 1) if smooth else None, index))
        led.exit[1 + k] += ex.sum(0)
        led.masked += (tau * (1 - wt_rf - wt_tr)[:, None]).sum(0)
        ntir = ntir + tir.long()
        tau = tau * wt_rf[:, None]
        peak = tau.max(1).values
        p = (peak / (roulette * entry)).clamp(max=1.)
        live = (peak > 0) & (torch.rand(len(p), generator=generator, dtype=p.dtype, device=p.device) < p)
        before = tau.sum(0)
        tau = torch.where(live[:, None], tau / p.clamp_min(1e-300)[:, None], torch.zeros_like(tau))
        led.roulette += before - tau.sum(0)
        Pc, D, tau, entry, ntir, index = P2[live], w_rf[live], tau[live], entry[live], ntir[live], index[live]
    led.trapped = tau.sum(0)
    led.orders = orders
    return led
