"""WL119A (D01) learned-operator code (torch): the WL86 ECRO operator family on the D01 layout, the Stage C2 free-factor fit at fixed
geometry, and the predeclared conditional extension EXC.

ECRO (model86.py, unchanged structure and hyperparameters: token 128, R 16, global rank 24, 3 message rounds, softplus heads):
  u = c . s ;  Bq = a . u ;  E1 = sum_state-rays Bq[hit, dbin] * cz * dOmega / kappa ;  u1 = c . E1 ;  yg = P . (sum_j area_j Q_j . u_j)
  B = a . (u1 + yg)
Differences from model86 (D01 layout only, no change of the operator form): per-patch state-ray cosines cz (D01's state rays are
seeded per patch; model86 shared one pattern); a D01-local 69-dim material vocabulary (common_d01.mat_row); N from the layout.
EXC (only when admitted by the Stage C2 rule): for the smooth-dielectric sphere patches g the once-scattered response and the
single-flight term use the analytic excursion operator T (tracer_d01.build_exc; geometry only, source-independent, linear, >= 0):
  Bq[g] = T . (s[g] / OMEGA_COS) ;  B[g] = T . (E1[g] / OMEGA_COS) + a[g] . yg[g]
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import common_d01 as C

NB, K, KAPPA = C.NB, C.K, C.KAPPA
DOMEGA = 2 * math.pi / NB
_zr = np.arange(C.NZ + 1) / C.NZ
OMEGA_COS = np.repeat(math.pi * (_zr[1:] ** 2 - _zr[:-1] ** 2) / C.NPHI, C.NPHI).astype(np.float32)
ARCH = {'token_dim': 128, 'channels_R': 16, 'global_rank': 24, 'message_rounds': 3}       # ECRO86 protocol architecture
TRAIN = {'steps': 24000, 'lr': 1e-3, 'lr_final': 1e-5, 'warmup_steps': 500, 'clip': 10.0}  # ECRO86 protocol training recipe


def bin_dirs():
    return torch.tensor(C.bin_dirs(), dtype=torch.float32)


class GeoState:
    """Tensors of one geometry: patch tables + state rays (hit, dbin, cz) + glass patch indices."""

    def __init__(self, z, dev):
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.N = int(np.asarray(z['pc']).shape[0])
        self.cen, self.nrm, self.tan, self.area = t(z['pc']), t(z['pn']), t(z['pt']), t(z['parea'])
        self.mat = t(z['pmat'], torch.long)
        self.hit = t(z['hit'], torch.int32).view(self.N, K)          # int32 / uint8 storage (Stage D keeps 512 geometries resident)
        self.dbin = t(z['dbin'], torch.uint8).view(self.N, K)
        self.rw = (t(z['cz']).view(self.N, K) * (DOMEGA / KAPPA))
        pm = np.asarray(z['pmat'])
        self.glass = t(np.nonzero(pm == C.MAT['diel'])[0], torch.long)


def mat_table(dev):
    return torch.tensor(np.stack([C.mat_row(m) for m in range(C.NMAT)]), dtype=torch.float32, device=dev)


def apply_factors(f, gs, s, exc=None, use_single=True, use_global=True):
    """s [L, N, NB, 3] -> B [L, N, NB, 3]; f = {'c','a','Q','P'}; exc: torch tensor T [NG*NB, NG*NB] or None."""
    Ls, N = s.shape[0], gs.N
    u = torch.einsum('nmcr,lnmc->lncr', f['c'], s)
    y = torch.zeros_like(u)
    oc = None
    use_exc = exc is not None and gs.glass.numel() > 0
    if use_exc:
        assert exc.shape[0] == gs.glass.numel() * NB, 'EXC is defined on the ECRO 8 x 4 sphere only'
        oc = torch.as_tensor(OMEGA_COS, device=s.device).view(1, 1, NB, 1)
        ng = gs.glass.numel()
    E1 = None
    if use_single:
        Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u)
        if use_exc:
            lin = (s[:, gs.glass] / oc).reshape(Ls, ng * NB, 3)
            bq_g = torch.einsum('ij,ljc->lic', exc, lin).reshape(Ls, ng, NB, 3)
            Bq = Bq.index_copy(1, gs.glass, bq_g)
        Bq = Bq.reshape(Ls, N * NB, 3)
        ok = (gs.hit >= 0).view(1, N * K, 1)
        idx = (gs.hit.clamp(min=0).long() * NB + gs.dbin.long()).view(-1)
        Lk = Bq[:, idx] * ok
        E1 = (Lk.view(Ls, N, NB, KAPPA, 3) * gs.rw.view(1, N, NB, KAPPA, 1)).sum(3)
        y = y + torch.einsum('nmcr,lnmc->lncr', f['c'], E1)
    yg = None
    if use_global:
        wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], u, gs.area)
        yg = torch.einsum('ncrp,lcp->lncr', f['P'], wq)
    if use_exc:
        # glass: the single-flight term goes through the excursion operator; the global term keeps a . yg
        yl = y.clone()
        yl[:, gs.glass] = 0.0
        B = torch.einsum('ndcr,lncr->lndc', f['a'], yl + (yg if yg is not None else 0.0))
        if use_single:
            lin = (E1[:, gs.glass] / oc).reshape(Ls, ng * NB, 3)
            bg = torch.einsum('ij,ljc->lic', exc, lin).reshape(Ls, ng, NB, 3)
            B = B.index_add(1, gs.glass, bg)
        return B
    if yg is not None:
        y = y + yg
    return torch.einsum('ndcr,lncr->lndc', f['a'], y)


def mlp(i, h, o, layers=2):
    mods = []; d = i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.SiLU()]; d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class ECRO(nn.Module):
    """model86.ECRO with the D01 material vocabulary and per-patch state-ray weights (generator unchanged)."""

    def __init__(self, dev):
        super().__init__()
        d, self.R, self.RHO, self.rounds = ARCH['token_dim'], ARCH['channels_R'], ARCH['global_rank'], ARCH['message_rounds']
        self.register_buffer('mat_states', mat_table(dev))
        self.register_buffer('bdirs', bin_dirs())
        self.mat_mlp = mlp(69, 64, 16, 1)
        self.inp = mlp(3 + 3 + 3 + 1 + 16 + 1, d, d, 1)
        self.msg = nn.ModuleList([nn.Linear(d, d) for _ in range(self.rounds)])
        self.glb = nn.ModuleList([nn.Linear(d, d) for _ in range(self.rounds)])
        self.upd = nn.ModuleList([mlp(3 * d, d, d, 1) for _ in range(self.rounds)])
        self.bin_emb = nn.Parameter(torch.randn(NB, 13) * 0.1)
        self.head_c = mlp(d + 16, d, 3 * self.R, 2)
        self.head_a = mlp(d + 16, d, 3 * self.R, 2)
        self.head_Q = mlp(d, d, 3 * self.RHO * self.R, 1)
        self.head_P = mlp(d, d, 3 * self.R * self.RHO, 1)
        with torch.no_grad():
            self.head_c[-1].bias.fill_(-2.0); self.head_a[-1].bias.fill_(-2.0)
            self.head_Q[-1].bias.fill_(-6.0); self.head_P[-1].bias.fill_(-6.0)

    def form_factors(self, gs):
        N = gs.N
        w = gs.rw / math.pi
        ok = gs.hit >= 0
        idx = (torch.arange(N, device=w.device).view(N, 1) * N + gs.hit.clamp(min=0).long())[ok]
        return torch.zeros(N * N, device=w.device).index_put_((idx,), w[ok], accumulate=True).view(N, N)

    def factors(self, gs):
        N = gs.N
        Ft = self.form_factors(gs)
        opn = 1.0 - Ft.sum(1, keepdim=True)
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, self.mat_mlp(self.mat_states[gs.mat]), opn], 1)
        t = self.inp(x)
        for l in range(self.rounds):
            m = Ft @ self.msg[l](t)
            gm = self.glb[l](t).mean(0, keepdim=True).expand(N, -1)
            t = t + self.upd[l](torch.cat([t, m, gm], 1))
        be = torch.cat([self.bdirs, self.bin_emb], 1)
        tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
        c = Fn.softplus(self.head_c(tb)).view(N, NB, 3, self.R)
        a = Fn.softplus(self.head_a(tb)).view(N, NB, 3, self.R)
        Q = Fn.softplus(self.head_Q(t)).view(N, 3, self.RHO, self.R)
        Pm = Fn.softplus(self.head_P(t)).view(N, 3, self.R, self.RHO)
        return {'c': c, 'a': a, 'Q': Q, 'P': Pm}

    def forward(self, gs, s, exc=None, **kw):
        return apply_factors(self.factors(gs), gs, s, exc=exc, **kw)


class FreeFactors(nn.Module):
    """Stage C2: the ECRO factor form with free per-patch parameters at ONE fixed geometry (no generator): capacity of the existing
    factorization (c, a: R 16; Q, P: rank 24; softplus >= 0) to represent the source -> HIGH map of that geometry."""

    def __init__(self, N, seed, R=ARCH['channels_R'], RHO=ARCH['global_rank']):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *sh: torch.randn(*sh, generator=g) * 0.1
        self.c = nn.Parameter(r(N, NB, 3, R) - 2.0); self.a = nn.Parameter(r(N, NB, 3, R) - 2.0)
        self.Q = nn.Parameter(r(N, 3, RHO, R) - 6.0); self.P = nn.Parameter(r(N, 3, R, RHO) - 6.0)

    def factors(self, gs=None):
        return {'c': Fn.softplus(self.c), 'a': Fn.softplus(self.a), 'Q': Fn.softplus(self.Q), 'P': Fn.softplus(self.P)}


def loss_fn(pred, tgt):
    """model86.loss_fn: relative L2 with the target's patch mean over bins + 5 % of the field mean."""
    den = tgt.mean(2, keepdim=True) + 0.05 * tgt.mean(dim=(1, 2, 3), keepdim=True)
    return (((pred - tgt) / den) ** 2).mean()


def field_metrics(p, fa, fb=None, mask=None):
    """Field errors of a prediction p against target replica(s) fa (fb): rel L1 against the replica mean, the target noise in the
    same units, and the debiased relative RMS (WL86: replica noise cancels in expectation). mask: patch subset [N] bool."""
    if mask is not None:
        p, fa = p[:, mask], fa[:, mask]
        fb = fb[:, mask] if fb is not None else None
    t = fa if fb is None else 0.5 * (fa + fb)
    R = {'rel_l1': float((p - t).abs().sum() / t.sum().clamp(min=1e-30))}
    if fb is not None:
        R['target_noise_rel_l1'] = float(0.5 * (fa - fb).abs().sum() / t.sum().clamp(min=1e-30))
        sq = float(((p - fa) * (p - fb)).sum()); sqd = float((fa * fb).sum())
        R['rel_rms_debiased'] = math.sqrt(max(sq, 0.0) / sqd) if sqd > 0 else None
        R['rel_rms_debiased_signed_sq'] = sq / sqd if sqd > 0 else None
    return R
