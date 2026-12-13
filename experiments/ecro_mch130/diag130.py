"""WL130 Stage A source-information diagnosis: exact atoms vs moment states, separated into encoding (same-moment witness) and
decoding / consumption (lumped-mass decode, nodal quadrature), at several lattice resolutions. Every arm feeds the exact WL128
optical response B0 and the exact flight, so the only difference is the source state.

Arms (lattice L in SRC (7, 3), SRCF (7, 7), L441 (3, 7), L511 (5, 11)):
  L_lm  moments of L, lumped-mass importance decoding (WL128 B0a / B0af)
  L_nd  moments of L consumed by nodal quadrature (each moment an atom at its node: reproduces every multilinear functional of the
        source coordinates exactly; a credible alternative linear consumption)
  L_ws  spatial same-moment witness (identical moments of L, atoms moved inside their lattice sub-cells along the two spatial axes)
  L_wa  angular same-moment witness (two angular axes)
Resolution sweep: ws<n> at (n, 3), wa<n> at (3, n). A witness response W and the exact response B0 share every moment of L, so
any linear consumption of L-moments returns the same output for both: its error is >= |W - B0| / 2 on one of the two inputs.
"""
import torch

import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A
import evalbc128 as E

DT, DEV = O.DT, O.DEV
LATS = {'SRC': A.SRC, 'SRCF': A.SRCF, 'L441': (3, 7), 'L511': (5, 11)}
SWEEP_XY = (7, 13, 17)
SWEEP_ANG = (3, 7, 15)


def nodal_atoms(pl, lat, alpha, eps=1e-6):
    w = alpha.abs().sum(1)
    idx = torch.nonzero(w > 0)[:, 0]
    cell = idx // lat.per
    q = lat.node_q()[idx % lat.per].clone().clamp(eps, 1 - eps)
    Pb, fi, wd = pl.ports.rays(cell // P.NB, cell % P.NB, q, +1)
    return Pb, fi, -wd, alpha[idx]


def witness_atoms(pl, lat, Pb, f, d_in, flux, axes, frac=0.9):
    pid, bn, q, _ = pl.ports.coords(Pb, f, -d_in, +1)
    hi = torch.as_tensor(lat.sizes, device=DEV, dtype=DT) - 1
    x = q.clamp(0, 1) * hi
    i = torch.minimum(x.floor(), hi - 1)
    fr = x - i
    dl = frac * torch.minimum(fr, 1 - fr) / hi
    qs = [q]
    for a in axes:
        nq = []
        for qq in qs:
            for sgn in (-1.0, 1.0):
                q2 = qq.clone(); q2[:, a] = qq[:, a] + sgn * dl[:, a]; nq.append(q2)
        qs = nq
    k = len(qs)
    cell = (pid * P.NB + bn).repeat(k)
    P2, f2, w2 = pl.ports.rays(cell // P.NB, cell % P.NB, torch.cat(qs), +1)
    return P2, f2, -w2, flux.repeat(k, 1) / k


def run(pl, atom_fn, lt, n_half, seed, batch=1 << 18):
    """atom_fn(n, gen) -> exact exterior incident atoms. Returns metrics of every arm against B0."""
    lats = {k: P.Lattice(*v) for k, v in LATS.items()}
    wits = [(f'{k}_ws', lats[k], (0, 1)) for k in LATS] + [(f'{k}_wa', lats[k], (2, 3)) for k in LATS]
    wits += [(f'ws{n}', P.Lattice(n, 3), (0, 1)) for n in SWEEP_XY] + [(f'wa{n}', P.Lattice(3, n), (2, 3)) for n in SWEEP_ANG]
    arms = ['B0'] + [w[0] for w in wits] + [f'{k}_{c}' for k in LATS for c in ('lm', 'nd')]
    res = {a: E.zero_maps() for a in arms}
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(int(seed) * 2 + h)
        ga = torch.Generator(device=DEV); ga.manual_seed(int(seed) * 2 + h + 7_000_001)
        sinks = {a: A.Sink(pl, lt, res[a][h]) for a in arms}
        alpha = {k: torch.zeros((pl.ports.NP * P.NB * l.per, 3), dtype=DT, device=DEV) for k, l in lats.items()}
        done = 0
        while done < n_half:
            nb = min(batch, n_half - done)
            Pb, f, d_in, flux = atom_fn(nb, g)
            flux = flux * (nb / n_half)
            for k, l in lats.items():
                alpha[k] += A.encode_source(pl, l, Pb, f, d_in, flux)
            A.arm_b0(pl, sinks['B0'], Pb, f, d_in, flux, ga)
            for nm, lat, ax in wits:
                A.arm_b0(pl, sinks[nm], *witness_atoms(pl, lat, Pb, f, d_in, flux, ax), ga)
            done += nb
        for k, l in lats.items():
            dn = 0
            while dn < n_half:
                nb = min(batch, n_half - dn)
                Pq, fq, dq, flq = A.decode_source(pl, l, alpha[k], nb, ga)
                A.arm_b0(pl, sinks[f'{k}_lm'], Pq, fq, dq, flq * (nb / n_half), ga)
                dn += nb
            Pn, fn, dn_, fln = nodal_atoms(pl, l, alpha[k])
            for s in range(0, Pn.shape[0], batch):
                A.arm_b0(pl, sinks[f'{k}_nd'], Pn[s:s + batch], fn[s:s + batch], dn_[s:s + batch], fln[s:s + batch], ga)
    out = {}
    for a in arms[1:]:
        m = E.metrics(res[a], res['B0'])
        out[a] = {k: m[k] for k in ('flux_rel', 'bias_0.78125', 'bias_1.5625', 'bias_3.125', 'bias_6.25', 'bias_25.0', 'core_capture',
                                     'fam_bias3', 'place')}
    out['noise_B0'] = E.halves_noise(res['B0'])
    out['fam_share'] = E.metrics(res['B0'], res['B0'])['fam_share']
    return out
