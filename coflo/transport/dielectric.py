"""Source-side dielectric boundary flux propagation."""

import torch

from .ledger import FluxLedger
from .state import BoundaryAtoms, ExitBatch


def propagate_atoms(domain, response, incident, generator, on_exit, *, max_internal_hits=64):
    """Propagate boundary flux and deliver each exit batch to on_exit."""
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
