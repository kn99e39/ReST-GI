"""WL139D candidate fix B: continuous within-address exit reconstruction for the address-level medium operator.

The WL139 MediumOperator (M0) writes each exit address of the medium boundary as address total x a learned
within-address profile (16 shared node modes mixed from the exit address features). That profile does not depend on
the neighbouring addresses, so the exit radiance steps at every patch, ring and sector boundary.

SmoothExitMedium keeps M0's address totals (same scattered kernel, same sampled ballistic term). It replaces the
learned profile by a reconstruction of the exit radiance from the neighbouring address averages:
- Gaussian partition-of-unity interpolation in world exit position (patch spacing) and world exit direction
  (bin spacing), evaluated at every lattice node;
- then rescaled per address, so each address total is exactly M0's.

General for any medium boundary on the carrier: the neighbours come from world positions and directions, not from
grid indices. Nothing is shape-specific.
"""
import math

import torch

DT = torch.float64


class SmoothExitMedium:
    def __init__(self, op, kp=9, sigma=0.6, chunk=8):
        car = op.car
        self.op, self.car, self.chunk = op, car, int(chunk)
        P = op.patches                                   # [Pm] sorted medium patches
        Pm, NB = len(P), car.NB
        dev = car.device
        self.sizes = (5, 5, 11, 11)
        ns, na = 5, 11
        half = lambda n: torch.full((n,), .5, dtype=DT, device=dev)
        # patch centres and bin-centre directions (world)
        q = torch.stack([half(Pm)] * 4, -1)
        Xp, _, _ = car.rays(P, torch.zeros_like(P), q)
        pb_p = P.repeat_interleave(NB)
        pb_b = torch.arange(NB, device=dev).repeat(Pm)
        _, _, Wb = car.rays(pb_p, pb_b, torch.stack([half(Pm * NB)] * 4, -1))
        Wb = Wb.view(Pm, NB, 3)
        # spatial node points [Pm, 25, 3]; angular node directions [Pm, NB, 121, 3]
        g = torch.linspace(0, 1, ns, dtype=DT, device=dev)
        uu, vv = torch.meshgrid(g, g, indexing="ij")
        uv = torch.stack([uu.reshape(-1), vv.reshape(-1)], -1)                       # [25, 2]
        qs = torch.cat([uv.repeat(Pm, 1), torch.full((Pm * ns * ns, 2), .5, dtype=DT, device=dev)], -1)
        Xs, _, _ = car.rays(P.repeat_interleave(ns * ns), torch.zeros(Pm * ns * ns, dtype=torch.long, device=dev), qs)
        Xs = Xs.view(Pm, ns * ns, 3)
        ga = torch.linspace(0, 1, na, dtype=DT, device=dev)
        zz, pp = torch.meshgrid(ga, ga, indexing="ij")
        za = torch.stack([zz.reshape(-1), pp.reshape(-1)], -1)                       # [121, 2]
        Wn = torch.empty(Pm, NB, na * na, 3, dtype=DT, device=dev)
        for p0 in range(0, Pm, 8):
            pc = P[p0:p0 + 8]
            n = len(pc)
            cp = pc.repeat_interleave(NB * na * na)
            cb = torch.arange(NB, device=dev).repeat_interleave(na * na).repeat(n)
            qa = torch.cat([torch.full((len(cp), 2), .5, dtype=DT, device=dev), za.repeat(n * NB, 1)], -1)
            _, _, w = car.rays(cp, cb, qa)
            Wn[p0:p0 + n] = w.view(n, NB, na * na, 3)
        # spacings: patch spacing = sqrt(mean patch area); bin spacing = sqrt(2 pi / NB) rad
        hx = sigma * float(car.patch_area[P].mean().sqrt())
        hw = sigma * math.sqrt(2 * math.pi / NB)
        d = torch.cdist(Xp, Xp)
        self.nbr = d.topk(min(kp, Pm), largest=False).indices                        # [Pm, kp] (includes itself)
        ds = ((Xs[:, :, None, :] - Xp[self.nbr][:, None, :, :]) ** 2).sum(-1)          # [Pm, 25, kp]
        self.ws = torch.exp(-ds / (2 * hx * hx)).to(torch.float32)
        self.Wn, self.Wb, self.hw = Wn.to(torch.float32), Wb.to(torch.float32), hw
        # measure per address and node volumes (lumped readout: node value / volume / measure = radiance)
        self.measure = (car.patch_area[P][:, None] * car.bin_projected[None, :]).to(torch.float32)   # [Pm, NB]
        axes = []
        for size in self.sizes:
            a = torch.full((size,), 1 / (size - 1), dtype=torch.float32, device=dev)
            a[0] *= .5
            a[-1] *= .5
            axes.append(a)
        vol = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).prod(-1)
        self.vol = vol.reshape(ns * ns, na * na)                                      # [25, 121]
        self.patches = P

    def profiles_from_totals(self, addr):
        """addr [Pm, NB, 3] address totals -> node values [Pm, NB, 25, 121, 3], each address summing to its total."""
        Pm, NB = addr.shape[:2]
        L = addr / self.measure[..., None].clamp_min(1e-30)                           # address-average radiance
        out = torch.empty(Pm, NB, 25, 121, 3, dtype=torch.float32, device=addr.device)
        for p0 in range(0, Pm, self.chunk):
            sl = slice(p0, p0 + self.chunk)
            nb = self.nbr[sl]                                                         # [c, kp]
            Wnb = self.Wb[nb]                                                         # [c, kp, NB', 3]
            cosang = torch.einsum("cbad,cjed->cbaje", self.Wn[sl], Wnb).clamp(-1, 1)  # [c, NB, 121, kp, NB']
            wa = torch.exp(-(2 * (1 - cosang)) / (2 * self.hw ** 2))
            T = torch.einsum("cbaje,cjek->cbajk", wa, L[nb])                          # [c, NB, 121, kp, 3]
            D = wa.sum(-1)                                                            # [c, NB, 121, kp]
            num = torch.einsum("csj,cbajk->cbsak", self.ws[sl], T)
            den = torch.einsum("csj,cbaj->cbsa", self.ws[sl], D)
            rad = num / den[..., None].clamp_min(1e-30)
            m = rad * self.vol[None, None, :, :, None]
            tot = m.sum((2, 3))
            out[sl] = m * (addr[sl] / tot.clamp_min(1e-30))[:, :, None, None, :]
            del cosang, wa, T, D, num, den, rad, m, tot
        return out

    def scattered(self, incident, out):
        op, car, NB = self.op, self.car, self.car.NB
        per_in = incident.lattice.per
        v = incident.values.view(car.NP, NB, per_in, 3)[op.patches].reshape(op.A, per_in, 3).to(torch.float32)
        m = torch.einsum("rn,anc->arc", op.basis, v)
        e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
        addr = torch.einsum("abc,ac->bc", op.K0, e0) + torch.einsum("abci,aic->bc", op.KG, ei)   # [A, 3]
        o = self.profiles_from_totals(addr.view(len(op.patches), NB, 3))
        ov = out.values.view(car.NP, NB, -1, 3)
        ov[op.patches] += o.reshape(len(op.patches), NB, -1, 3).to(ov.dtype)
        return out

    def __call__(self, incident, out, *, adapter, launches, packets, seed):
        self.scattered(incident, out)
        self.op.ballistic(adapter, incident, out, launches=launches, packets=packets, seed=seed)
        return out
