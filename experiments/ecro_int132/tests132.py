"""WL132 core tests (torch only). Run: python tests132.py  (any stack with torch; GPU if available).

T1 scalar parity: ECROH2(SCALAR).factors + apply_h2 + bin_mean_tables == model86.ECRO.apply (single and global), same weights.
T2 trunk parity: ECROH2(Basis()).factors c/a/Q/P == model86.ECRO.factors bitwise (phi is an addition only).
T3 hats: spatial / angular partition of unity, masses sum to 1, phi mass-normalised.
T4 functional scalar compatibility: node-mass mean of the functional single-flight latent == scalar flight on the node-mass mean
   source (exact up to float rounding) when all spatial sender hats are equal to the mass (uniform sender interpolation).
T5 linearity / non-negativity of the functional chain (superposition, zero -> zero).
"""
import math, sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core132 as C  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class FakeGS:
    def __init__(self, N, K, dev, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.N = N
        self.cen = torch.rand(N, 3, generator=g).to(dev) * 4 - 2
        n = torch.randn(N, 3, generator=g); self.nrm = (n / n.norm(dim=1, keepdim=True)).to(dev)
        t = torch.randn(N, 3, generator=g); t = t - (t * n).sum(1, keepdim=True) * n
        self.tan = (t / t.norm(dim=1, keepdim=True)).to(dev)
        self.area = (torch.rand(N, generator=g) * 0.05 + 0.01).to(dev)
        self.mat = torch.randint(0, 6, (N,), generator=g).to(dev)
        hit = torch.randint(-1, N, (N, K), generator=g)
        self.hit = hit.to(dev)
        self.dbin = torch.randint(0, C.NB, (N, K), generator=g).to(dev)


def t1_t2(res):
    torch.manual_seed(1)
    N, K = 300, 512
    gs = FakeGS(N, K, DEV)
    nat = C.M86.ECRO().to(DEV)
    with torch.no_grad():
        for p in nat.parameters():
            p.add_(0.05 * torch.randn_like(p))
    s = torch.rand(2, N, C.NB, 3, device=DEV)
    with torch.no_grad():
        f0 = nat.factors(gs)
        B1 = nat.apply(f0, gs, s, use_global=False); B2 = nat.apply(f0, gs, s, use_single=False)
        h2s = C.ECROH2(C.SCALAR, native=nat).to(DEV)
        f1 = h2s.factors(gs)
        res['T2_trunk_bitwise_scalar'] = all(bool(torch.equal(f0[k], f1[k])) for k in 'caQP')
        h2f = C.ECROH2(C.Basis(), native=nat).to(DEV)
        f2 = h2f.factors(gs)
        res['T2_trunk_bitwise_functional'] = all(bool(torch.equal(f0[k], f2[k])) for k in 'caQP')
        rel = C.relation_from_native(gs, rw_shared=nat.rw)
        out = C.apply_h2(f1, gs, rel, s.unsqueeze(2), torch.ones(N, 1, device=DEV), C.SCALAR)
        Bs, Bt = C.bin_mean_tables(f1, out['y_single'], out['y_tail'], torch.ones(N, 1, device=DEV))
        rs = float((Bs - B1).abs().max() / B1.abs().max()); rt = float((Bt - B2).abs().max() / B2.abs().max())
        res['T1_single_max_rel'] = rs; res['T1_tail_max_rel'] = rt
        res['T1_pass'] = rs < 1e-5 and rt < 1e-5


def t3(res):
    b = C.Basis()
    u = torch.rand(10000, dtype=torch.float64); v = torch.rand(10000, dtype=torch.float64)
    h = b.spatial(u, v)
    res['T3_spatial_pou'] = float((h.sum(-1) - 1).abs().max())
    res['T3_spatial_mass_mc'] = h.mean(0).tolist()
    res['T3_angular_mass'] = b.angular_mass().tolist()
    res['T3_angular_mass_sum'] = float(b.angular_mass().sum())
    res['T3_pass'] = res['T3_spatial_pou'] < 1e-12 and abs(res['T3_angular_mass_sum'] - 1) < 1e-6


def t4_t5(res):
    torch.manual_seed(2)
    N, K = 200, 512
    gs = FakeGS(N, K, DEV, seed=3)
    b = C.Basis()
    h2 = C.ECROH2(b).to(DEV)
    with torch.no_grad():
        for p in h2.parameters():
            p.add_(0.05 * torch.randn_like(p))
        f = h2.factors(gs)
        mu = h2.mu
        res['T3_phi_mass_norm_err'] = float(((f['phi'] * mu).sum(-1) - 1).abs().max())
        S, A = b.S, b.A
        g = torch.Generator().manual_seed(5)
        mass = torch.full((N, S), 0.0, device=DEV)
        mass[:] = (C.tent_mass(3).view(3, 1) * C.tent_mass(3).view(1, 3)).flatten().to(DEV)
        # uniform sender interpolation: hs = mass (so interpolated u = mass-mean u); hr = hat / mass at random origins
        uo = torch.rand(N * K, generator=g).to(DEV); vo = torch.rand(N * K, generator=g).to(DEV)
        hr = b.spatial(uo, vo) / mass.repeat_interleave(K, 0)
        tz = torch.rand(N * K, generator=g).to(DEV); tp = torch.rand(N * K, generator=g).to(DEV)
        ga = b.angular(tz, tp)
        rw = h2.native.rw.view(1, K).expand(N, K).reshape(-1)
        rel = C.Relation(N, K, K // C.NB, gs.hit.reshape(-1), gs.dbin.reshape(-1), rw, hr=hr,
                         hs=mass.repeat_interleave(K, 0) * 0 + mass[0], ga=ga)
        sigma = torch.rand(2, N, S, C.NB, 3, device=DEV)
        out = C.apply_h2(f, gs, rel, sigma, mass, b)
        e = out['e']
        # scalar compatibility of the deposit: sum_s m_s e_s == scalar E1 of the same rays
        relS = C.Relation(N, K, K // C.NB, rel.hit, rel.dbin, rw, hr=torch.ones(N * K, 1, device=DEV),
                          hs=torch.ones(N * K, 1, device=DEV), ga=ga)
        u = C.node_activations(f, sigma)
        um = torch.einsum('ns,lnscr->lncr', mass, u).unsqueeze(2)
        eS = C.flight(f, relS, um, C.Basis(1, 1, 3, 3))
        em = torch.einsum('ns,lnsmc->lnmc', mass, e)
        res['T4_deposit_scalar_compat_max_rel'] = float((em - eS[:, :, 0]).abs().max() / eS.abs().max())
        # linearity
        s2 = torch.rand_like(sigma)
        o2 = C.apply_h2(f, gs, rel, s2, mass, b); o12 = C.apply_h2(f, gs, rel, sigma + s2, mass, b)
        res['T5_superposition_max_rel'] = float((o12['y_single'] - out['y_single'] - o2['y_single']).abs().max()
                                                / o12['y_single'].abs().max())
        oz = C.apply_h2(f, gs, rel, torch.zeros_like(sigma), mass, b)
        res['T5_zero'] = float(oz['y_single'].abs().max()) == 0.0
        res['T5_nonneg'] = bool((out['y_single'] >= 0).all())
        res['T45_pass'] = (res['T4_deposit_scalar_compat_max_rel'] < 1e-5 and res['T5_superposition_max_rel'] < 1e-5
                           and res['T5_zero'] and res['T5_nonneg'] and res['T3_phi_mass_norm_err'] < 1e-5)


if __name__ == '__main__':
    res = {'device': DEV, 'torch': torch.__version__}
    t1_t2(res); t3(res); t4_t5(res)
    res['all_pass'] = bool(res['T1_pass'] and res['T2_trunk_bitwise_scalar'] and res['T2_trunk_bitwise_functional']
                           and res['T3_pass'] and res['T45_pass'])
    print(json.dumps(res, indent=1))
    sys.exit(0 if res['all_pass'] else 1)
