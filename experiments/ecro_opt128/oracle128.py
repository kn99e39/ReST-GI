"""WL128 B0 / C0: independent exact optical oracle at the room receivers (light atoms -> exact domain response -> exact flight).

Smooth domains: deterministic branch enumeration (R, T R^k T up to KMAX = 64 internal reflections; trapped remainder recorded).
Rough domain: GGX splitting estimator (one visible-normal sample per interaction, both continuations followed).
Outputs per run: receiver flux maps [2 halves, NFAM + 1, NBIN, 3] (independent atom streams -> precision by halves), the per-branch
exit flux (k histogram), and the energy ledger (incident = deposited + escaped/blocked + absorbed + trapped + lost + masked).
"""
import math, time
import numpy as np
import torch

import optics128 as O
import scene128 as S

DT, DEV = O.DT, O.DEV
KMAX = 64


def run(pl, lt, n_atoms, seed, batch=1 << 20, kmax=KMAX, source='light', beam=None, ledger_only=False):
    maps = torch.zeros((2, S.NFAM + 1, S.NBIN, 3), dtype=DT, device=DEV)
    kflux = torch.zeros((kmax + 2, 3), dtype=DT, device=DEV)          # exit flux by branch index b (0 = R, 1 + k)
    led = {k: torch.zeros(3, dtype=DT, device=DEV) for k in ('incident', 'exit', 'deposited', 'absorbed', 'trapped', 'lost', 'masked')}
    t0 = time.time()
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(int(seed) * 2 + h)
        done = 0
        while done < n_atoms // 2:
            nb = min(batch, n_atoms // 2 - done)
            if source == 'light':
                Pb, f, d_in, flux = S.atoms(pl, lt, nb, g)
                flux = flux * (nb / (n_atoms // 2))                          # atoms() normalises by its own n
            else:
                Pb, f, d_in, flux = S.beam_atoms(pl, beam, nb, g)
                flux = flux * (nb / (n_atoms // 2))
            led['incident'] += flux.sum(0)

            def cb(b, o, w, tau, face, plen, ntir):
                fl = flux * tau
                if b < kflux.shape[0]:
                    kflux[b] += fl.sum(0)
                led['exit'] += fl.sum(0)
                if not ledger_only:
                    led['deposited'] += S.fly(pl, lt, o, w, fl, maps[h], S.branch_family(b), (ntir >= 1) if b > 0 else None)
            ex = O.exits(pl.dom, Pb, f, d_in, gen=g, kmax=kmax, cb=cb)
            led['absorbed'] += (flux * ex.absorbed).sum(0); led['trapped'] += (flux * ex.trapped).sum(0)
            led['lost'] += (flux * ex.lost).sum(0); led['masked'] += (flux * ex.masked).sum(0)
            done += nb
    out = {'maps': maps, 'kflux': kflux, 'ledger': {k: v.cpu().numpy().tolist() for k, v in led.items()}, 'seconds': time.time() - t0,
           'n_atoms': int(n_atoms), 'seed': int(seed)}
    inc = led['incident']
    out['closure'] = float(((led['exit'] + led['absorbed'] + led['trapped'] + led['lost'] + led['masked']) / inc - 1).abs().max())
    return out
