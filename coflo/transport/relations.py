"""Patch relations from state rays (manuscript Eq. 21).

  F[p, j] = (1 / pi) sum_{k : h(p, k) = j} w_pk

Rays leave uniform points of patch p in cosine-distributed directions (direction bin drawn by its projected solid
angle, within-bin coordinates uniform), so every ray carries w_pk = pi / N and F[p, j] is the fraction of the N rays
that reach patch j on its front side. 1 - sum_j F[p, j] is the open-space fraction (rays that leave the carrier, hit
an emitter or a non-carrier shape, or reach a back side). The scalar relation feeds only the generator's feature
aggregation; radiance application uses the directional coupling C(G).
"""

import torch

from ..physical.interop import index_torch, to_torch3
from ..physical.tracing import depart, intersect

CHUNK = 1 << 21


def form_factors(adapter, carrier, rays_per_patch, seed):
    """Dense F [P, P] float32 and open fraction [P] float32 for the current geometry."""
    dev = carrier.device
    P = carrier.NP
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    F = torch.zeros(P * P, dtype=torch.float64, device=dev)
    total = P * rays_per_patch
    prob = carrier.bin_projected / carrier.bin_projected.sum()
    for s in range(0, total, CHUNK):
        n = min(CHUNK, total - s)
        patch = torch.arange(s, s + n, device=dev) // rays_per_patch
        bins = torch.multinomial(prob, n, replacement=True, generator=gen)
        q = torch.rand((n, 4), generator=gen, dtype=torch.float64, device=dev)
        if hasattr(carrier, "uniform_q"):                 # rays leave uniformly in patch area
            q = carrier.uniform_q(patch, q)
        point, _, w = carrier.rays(patch, bins, q)
        packets = depart(point, w, torch.ones_like(point))
        si, index, valid = intersect(adapter, packets)
        hit = index_torch(index)
        ok = valid.torch().bool()
        normal = to_torch3(si.n)
        ok &= (normal * w).sum(-1) < 0                     # front side of the receiver
        if not ok.any():
            continue
        rows = torch.nonzero(ok)[:, 0]
        j, _, _, _, _, _ = carrier.locate(hit[rows], to_torch3(si.p)[rows], -w[rows], index_torch(si.prim_index)[rows])
        F.index_add_(0, patch[rows] * P + j, torch.ones(len(rows), dtype=torch.float64, device=dev))
    F = (F / rays_per_patch).view(P, P)
    return F.to(torch.float32), (1 - F.sum(1)).clamp_min(0).to(torch.float32)
