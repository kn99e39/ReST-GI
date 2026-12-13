"""WL130 development probe (non-evidence): H2 source-state consumption on the WL128 fixtures at development lights.

Arms (all fed to the exact WL128 optical response B0 and flown to the WL128 receiver maps):
  B0     exact source atoms
  A_lm   SRC (7, 3) moments, historical lumped-mass importance decoding (WL128 B0a)
  A_nd   SRC moments consumed by nodal quadrature: each moment is an atom at its lattice node (linear in the moments; reproduces
         every multilinear functional of the source coordinates exactly)
  F_lm   SRCF (7, 7) moments, lumped-mass decoding (WL128 B0af)
  F_nd   SRCF moments, nodal quadrature
"""
import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_opt128'))
import torch
import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A
import evalbc128 as E

DT, DEV = O.DT, O.DEV


def nodal_atoms(pl, lat, alpha, eps=1e-6):
    """Moments -> nodal atoms (P, face, d_in, flux): atom n sits at the lattice node q_n of its (patch, bin) cell."""
    w = alpha.abs().sum(1)
    idx = torch.nonzero(w > 0)[:, 0]
    cell = idx // lat.per
    q = lat.node_q()[idx % lat.per].clone().clamp(eps, 1 - eps)
    Pb, fi, wd = pl.ports.rays(cell // P.NB, cell % P.NB, q, +1)
    return Pb, fi, -wd, alpha[idx]


def witness_atoms(pl, lat, Pb, f, d_in, flux, axes, frac=0.9):
    """Same-moment witness: every atom is replaced by 2^len(axes) atoms at the corners of a box q +- delta (delta_a = frac x the
    distance to the nearer edge of the atom's lattice sub-cell along axis a), each carrying flux / 2^len(axes). The multilinear
    hats are affine along each axis inside a sub-cell, so every moment of the lattice is unchanged exactly."""
    pid, bn, q, _ = pl.ports.coords(Pb, f, -d_in, +1)
    hi = torch.as_tensor(lat.sizes, device=DEV, dtype=DT) - 1
    x = q.clamp(0, 1) * hi
    i = torch.minimum(x.floor(), hi - 1)
    fr = x - i
    dl = frac * torch.minimum(fr, 1 - fr) / hi                      # in q units
    qs = [q]
    for a in axes:
        nq = []
        for qq in qs:
            for sgn in (-1.0, 1.0):
                q2 = qq.clone(); q2[:, a] = qq[:, a] + sgn * dl[:, a]; nq.append(q2)
        qs = nq
    k = len(qs)
    Q = torch.cat(qs)
    cell = (pid * P.NB + bn).repeat(k)
    P2, f2, w2 = pl.ports.rays(cell // P.NB, cell % P.NB, Q, +1)
    return P2, f2, -w2, flux.repeat(k, 1) / k


def run(name, n_half, seed, light_idx):
    pl = S.placement(name)
    lt = S.sample_lights(1280001, 4, S.LIGHT_AVOID)[light_idx]
    LAT = {'SRC': A.SRC, 'SRCF': A.SRCF, 'L441': (3, 7), 'L511': (5, 11)}
    lats = {k: P.Lattice(*v) for k, v in LAT.items()}
    arms = ['B0'] + [f'{k}_{c}' for k in LAT for c in ('lm', 'wa', 'ws')]
    res = {a: E.zero_maps() for a in arms}
    tm = {a: 0.0 for a in arms}
    batch = 1 << 18
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(seed * 2 + h)
        ga = torch.Generator(device=DEV); ga.manual_seed(seed * 2 + h + 7_000_001)
        sinks = {a: A.Sink(pl, lt, res[a][h]) for a in arms}
        alpha = {k: torch.zeros((pl.ports.NP * P.NB * l.per, 3), dtype=DT, device=DEV) for k, l in lats.items()}
        done = 0
        while done < n_half:
            nb = min(batch, n_half - done)
            Pb, f, d_in, flux = S.atoms(pl, lt, nb, g)
            flux = flux * (nb / n_half)
            for k, l in lats.items():
                alpha[k] += A.encode_source(pl, l, Pb, f, d_in, flux)
            t0 = time.time(); A.arm_b0(pl, sinks['B0'], Pb, f, d_in, flux, ga); torch.cuda.synchronize(); tm['B0'] += time.time() - t0
            for k, l in lats.items():
                for c, axes in (('wa', (2, 3)), ('ws', (0, 1))):
                    Pw, fw, dw, flw = witness_atoms(pl, l, Pb, f, d_in, flux, axes)
                    A.arm_b0(pl, sinks[f'{k}_{c}'], Pw, fw, dw, flw, ga)
            done += nb
        for k in lats:
            lm = f'{k}_lm'
            t0 = time.time()
            dn = 0
            while dn < n_half:
                nb = min(batch, n_half - dn)
                Pq, fq, dq, flq = A.decode_source(pl, lats[k], alpha[k], nb, ga)
                A.arm_b0(pl, sinks[lm], Pq, fq, dq, flq * (nb / n_half), ga)
                dn += nb
            torch.cuda.synchronize(); tm[lm] += time.time() - t0
    out = {}
    for a in arms[1:]:
        m = E.metrics(res[a], res['B0'])
        out[a] = {'flux_rel': m['flux_rel'], 'bias_0.78': m['bias_0.78125'], 'bias_1.56': m['bias_1.5625'], 'bias_3.125': m['bias_3.125'],
                  'bias_6.25': m['bias_6.25'], 'core': m['core_capture'], 'fam_bias3': m['fam_bias3'], 'place': m['place']}
    out['noise_B0'] = E.halves_noise(res['B0'])
    out['seconds'] = tm
    return out


if __name__ == '__main__':
    name = sys.argv[1]; n_half = int(sys.argv[2]); li = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    r = run(name, n_half, 130001, li)
    tag = f'{name}_L{li}'
    for a, v in r.items():
        if a in ('noise_B0', 'seconds'):
            print(a, {k: round(x, 4) for k, x in v.items()}); continue
        print(f"{a:8s} flux {v['flux_rel']:+.4f} bias .78/1.56/3.1/6.25 {v['bias_0.78']:.3f} {v['bias_1.56']:.3f} {v['bias_3.125']:.3f} "
              f"{v['bias_6.25']:.3f} core {v['core']:.3f} fam3 {[None if x is None else round(x, 3) for x in v['fam_bias3']]}")
    outp = HERE.parent.parent / 'results' / 'mch130' / 'dev' / 'src' / f'{tag}.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(r, indent=1, default=float))
