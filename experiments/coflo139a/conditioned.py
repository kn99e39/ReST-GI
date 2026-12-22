"""WL139A Stage 1 development diagnostics (not canonical): entry-conditioned exit profile tables from physical walks
and their application in place of the WL139 kernel's exit-only profile. Superseded by design decision 2 of the
WL139A worklog; kept so that the recorded oracle rows can be reproduced."""
import torch

from coflo.physical.interop import rng, to_dr3, to_torch3, to_torch_rgb
from coflo.physical.tracing import medium_walk
from coflo.training.medium_training import hat2


def profile_statistics(adapter, carrier, spec_index, patches, per_address, seed, chunk_addresses=256,
                       entry_direction=None, moments=True):
    """Entry-conditioned exit profile statistics of scattered exits (WL139A), from walks like walk_statistics (unit
    flux entering at uniform points of every boundary address, in directions uniform in the bin's projected solid
    angle):

      Tsp[p, a', t, m, c]    exit flux on the spatial nodes t (5 x 5) of exit address a' by entry patch p: m = 0 the
                             flux, m = 1..4 the flux times (q_i - 1/2) of the entry coordinates i = u, v, zz, pp
      Tang[p, a', w, m, c]   the same on the angular nodes w (11 x 11)
    moments=False keeps m = 0 only. Patches in `patches` order, addresses patch-major (as boundary_addresses).
    entry_direction (diagnostics only): callable (points [n, 3]) -> directions away from the surface replacing the
    bin's sampled entry directions; entries whose replacement points into the surface are dropped."""
    import mitsuba as mi
    dev, NB = carrier.device, carrier.NB
    Pm = len(patches)
    M = 5 if moments else 1
    addresses = (patches[:, None] * NB + torch.arange(NB, device=dev)[None]).reshape(-1)
    A = len(addresses)
    index_of = torch.full((carrier.NP * NB,), -1, dtype=torch.long, device=dev)
    index_of[addresses] = torch.arange(A, device=dev)
    Tsp = torch.zeros(Pm * A * 25 * M, 3, dtype=torch.float32, device=dev)
    Tang = torch.zeros(Pm * A * 121 * M, 3, dtype=torch.float32, device=dev)
    gen_t = torch.Generator(device=dev).manual_seed(int(seed))
    for a0 in range(0, A, chunk_addresses):
        rows = torch.arange(a0, min(a0 + chunk_addresses, A), device=dev)
        cell = addresses[rows].repeat_interleave(per_address)
        row = rows.repeat_interleave(per_address)
        q = torch.rand((len(cell), 4), generator=gen_t, dtype=torch.float64, device=dev)
        point, nrm, w = carrier.rays(cell // NB, cell % NB, q)
        front = torch.ones(len(cell), dtype=torch.bool, device=dev)
        if entry_direction is not None:
            w = entry_direction(point)
            front = (w * nrm).sum(-1) > 1e-6
        gen = rng(len(cell), (seed * 7919 + a0) & 0x7FFFFFFF)
        p_exit, w_exit, b, scattered = medium_walk(adapter, to_dr3(point, mi.Point3f), to_dr3(-w), gen, mi.Bool(True))
        pe, we, bt = to_torch3(p_exit), to_torch3(w_exit), to_torch_rgb(b)
        ok = scattered.torch().bool() & (bt.sum(1) > 0) & torch.isfinite(bt).all(1) & front
        surface = torch.full((int(ok.sum()),), spec_index, dtype=torch.long, device=dev)
        patch, bins, qe, _ = carrier.address(surface, pe[ok], we[ok])
        out = index_of[patch * NB + bins]
        good = out >= 0
        r, o, wt = row[ok][good], out[good], (bt[ok][good] / per_address).to(torch.float32)
        qin, qe = q[ok][good], qe[good]
        mw = torch.cat([torch.ones_like(qin[:, :1]), qin - .5], 1)[:, :M].to(torch.float32)     # [n, M]
        wm = wt[:, None, :] * mw[:, :, None]                                                    # [n, M, 3]
        base = (r // NB)[:, None] * A + o[:, None]
        for T, (node, weight), n in ((Tsp, hat2(qe[:, :2], 5), 25), (Tang, hat2(qe[:, 2:], 11), 121)):
            flat = ((base * n + node)[:, :, None] * M + torch.arange(M, device=dev)[None, None])    # [n, 4, M]
            T.index_add_(0, flat.reshape(-1), (weight.to(torch.float32)[:, :, None, None] * wm[:, None]).reshape(-1, 3))
    return Tsp.view(Pm, A, 25, M, 3), Tang.view(Pm, A, 121, M, 3)



def set_conditioned_profiles(self, spatial, angular):
    """Entry-conditioned within-address exit profiles (WL139A), replacing the exit-only profile.

      spatial [P_m, A, 25, M, 3]    exit flux on the spatial nodes (5 x 5) of exit address a' per unit flux
                                    entering patch p (m = 0), and its first entry-moment terms (m = 1..4: the
                                    derivative with respect to the entry moments e_i - e_0 / 2 of the incident
                                    state, i = u, v, zz, pp; M = 1 drops them)
      angular [P_m, A, 121, M, 3]   the same on the angular nodes (11 x 11) of a'

    M_scat mixes them with the actual incident flux: the exit spatial (angular) marginal at a' is
    sum_p Z0[p, a'] T0[p, a'] + sum_i Zi[p, a'] Ti[p, a'], with Z0 = sum_b K0[(p, b), a'] e_0 and
    Zi = sum_b K0[(p, b), a'] (e_i - e_0 / 2) / e-weighted, clamped non-negative and normalised; the outgoing node
    values are the product of the two marginals times the unchanged address total. Patches are in self.patches
    order, addresses patch-major. Only the shapes over the nodes matter; the totals stay those of K0 and g."""
    Pm = len(self.patches)
    assert spatial.shape[:3] == (Pm, self.A, 25) and angular.shape[:3] == (Pm, self.A, 121)
    assert spatial.dim() == 5 and angular.dim() == 5 and spatial.shape[3] in (1, 5) and angular.shape[3] in (1, 5)
    self.conditioned = (spatial.to(torch.float32), angular.to(torch.float32))

def conditioned_profile(self, m):
    """m [A, 5, 3] entry moments (e_0, then e_i - e_0 / 2) -> exit profiles [A, 25 * 121, 3]."""
    Pm, NB = len(self.patches), self.car.NB
    K = self.K0.view(Pm, NB, self.A, 3)
    Z = torch.einsum("pbac,pbmc->pamc", K, m.view(Pm, NB, 5, 3))             # [P, A, 5, 3]
    marg = []
    for T in self.conditioned:
        M = T.shape[3]
        x = torch.einsum("pamc,patmc->atc", Z[:, :, :M], T)
        x = x.clamp_min(0)
        marg.append(x / x.sum(1, keepdim=True).clamp_min(1e-30))
    del Z
    sp, ang = marg
    return (sp[:, :, None] * ang[:, None]).reshape(self.A, -1, 3)


def scattered_conditioned(self, incident, out):
    """out += M_scat[incident] of the WL139 kernel with the conditioned profiles set by set_conditioned_profiles."""
    car, NB = self.car, self.car.NB
    per_in = incident.lattice.per
    v = incident.values.view(car.NP, NB, per_in, 3)[self.patches].reshape(self.A, per_in, 3).to(torch.float32)
    m = torch.einsum("rn,anc->arc", self.basis, v)
    e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
    addr = torch.einsum("abc,ac->bc", self.K0, e0) + torch.einsum("abci,aic->bc", self.KG, ei)
    o = conditioned_profile(self, torch.cat([e0[:, None], ei], 1)) * addr[:, None]
    ov = out.values.view(car.NP, NB, -1, 3)
    ov[self.patches] += o.reshape(len(self.patches), NB, -1, 3).to(ov.dtype)
    return out
