"""Per-asset training of the learned medium scatter kernel (WL139 decision 6, B2c).

Training data are physical walks through the homogeneous medium (coflo.physical.tracing.medium_walk, reference-side
computation) from every boundary address: unit flux enters at uniform points of the patch, in directions uniform in
the bin's projected solid angle. Each refresh accumulates, for scattered exits only,

  S0[a, a', c]      = E[w_c]                                   address-level kernel
  S1[a, a', c, i]   = E[w_c (q_i - 1/2)]                       first within-address entry moments
  X[a', node, c]    = exit flux on the outgoing lattice nodes   exit within-address distribution

The kernel K0 = alpha p is fitted by: the cross-entropy of each entry's exit distribution p against the sampled
exits (the exits are samples of that distribution, so every exit counts by its sampled flux, tail included; a linear
squared error on the sparse entries leaves the far tail one to two orders of magnitude low, development observation);
the relative error of the albedo alpha against the row totals; and Eq. 20-style normalised squared errors (row
normaliser: the target's mean over exits plus 5 % of the field mean) on the within-address entry moments and on the
exit profiles. Refreshes use new random streams, so the fit sees independent unbiased estimates.
"""

import math
import time

import torch

from ..physical.interop import rng, to_dr3, to_torch3, to_torch_rgb
from ..physical.tracing import medium_walk
from ..transport.lattice import HatLattice
from ..transport.medium import ScatterKernel, boundary_addresses


def walk_statistics(adapter, carrier, spec_index, patches, per_address, seed, chunk_addresses=256):
    import mitsuba as mi
    dev, NB = carrier.device, carrier.NB
    addresses = (patches[:, None] * NB + torch.arange(NB, device=dev)[None]).reshape(-1)
    A = len(addresses)
    index_of = torch.full((carrier.NP * NB,), -1, dtype=torch.long, device=dev)
    index_of[addresses] = torch.arange(A, device=dev)
    lattice = HatLattice(5, 11)
    S0 = torch.zeros(A * A, 3, dtype=torch.float32, device=dev)
    S1 = torch.zeros(A * A, 3, 4, dtype=torch.float32, device=dev)
    X = torch.zeros(A * lattice.per, 3, dtype=torch.float32, device=dev)
    gen_t = torch.Generator(device=dev).manual_seed(int(seed))
    for a0 in range(0, A, chunk_addresses):
        rows = torch.arange(a0, min(a0 + chunk_addresses, A), device=dev)
        cell = addresses[rows].repeat_interleave(per_address)
        row = rows.repeat_interleave(per_address)
        q = torch.rand((len(cell), 4), generator=gen_t, dtype=torch.float64, device=dev)
        point, _, w = carrier.rays(cell // NB, cell % NB, q)
        gen = rng(len(cell), (seed * 7919 + a0) & 0x7FFFFFFF)
        p_exit, w_exit, b, scattered = medium_walk(adapter, to_dr3(point, mi.Point3f), to_dr3(-w), gen, mi.Bool(True))
        pe, we, bt = to_torch3(p_exit), to_torch3(w_exit), to_torch_rgb(b)
        ok = scattered.torch().bool() & (bt.sum(1) > 0) & torch.isfinite(bt).all(1)
        surface = torch.full((int(ok.sum()),), spec_index, dtype=torch.long, device=dev)
        patch, bins, qe, _ = carrier.address(surface, pe[ok], we[ok])
        out = index_of[patch * NB + bins]
        good = out >= 0
        r, o, wt = row[ok][good], out[good], (bt[ok][good] / per_address).to(torch.float32)
        flat = r * A + o
        S0.index_add_(0, flat, wt)
        S1.index_add_(0, flat, wt[:, :, None] * (q[ok][good] - .5).to(torch.float32)[:, None, :])
        node, weight = lattice.stencil(qe[good])
        addr = (o[:, None] * lattice.per + node).reshape(-1)
        X.index_add_(0, addr, (weight[:, :, None] * wt[:, None, :]).reshape(-1, 3).to(torch.float32))
    return S0.view(A, A, 3), S1.view(A, A, 3, 4), X.view(A, lattice.per, 3)


def train_kernel(adapter, carrier, spec_index, to_object, *, steps, seed, per_address=4096, refresh=200,
                 entries_per_step=48, lr=1e-3, lr_final=1e-5, warmup=200, log=None, kernel=None, device="cuda"):
    """Fits a ScatterKernel to physical walk statistics of the asset in its current pose. Returns (kernel, history)."""
    torch.manual_seed(int(seed))
    patches, feats = boundary_addresses(carrier, spec_index, to_object)
    A = len(feats)
    fresh = kernel is None
    kernel = (kernel or ScatterKernel()).to(device).train()
    opt = torch.optim.Adam(kernel.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(int(seed))

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup)
        return lr_final + .5 * (lr - lr_final) * (1 + math.cos(math.pi * x))

    history, t0 = [], time.time()
    for step in range(steps):
        if step % refresh == 0:
            S0, S1, X = walk_statistics(adapter, carrier, spec_index, patches, per_address, seed * 1000 + step)
            den = S0.mean(1, keepdim=True) + .05 * S0.mean()                       # [A, 1, 3]
            prof = X / X.sum(1, keepdim=True).clamp_min(1e-30)                     # [A, per, 3]
            pden = 1.0 / prof.shape[1]                                             # uniform profile value
            valid = X.sum(1).min(1).values > 0
            total = S0.sum(1)                                                       # [A, 3] scattered albedo
            shape = S0 / total[:, None].clamp_min(1e-30)                            # exit distributions
            entropy = -(shape * torch.log(shape.clamp_min(1e-30))).sum(1)           # [A, 3]
            if step == 0 and fresh:
                with torch.no_grad():                                               # start at the mean albedo
                    kernel.entry[-1].bias.copy_(torch.log(torch.expm1(total.mean(0).clamp_min(1e-6))))
        for g in opt.param_groups:
            g["lr"] = rate(step)
        rows = torch.randperm(A, generator=gen)[:entries_per_step].to(device)
        K0, logp, G = kernel.rows(feats[rows], feats)
        d = den[rows]
        # exits are samples of each entry's exit distribution: cross-entropy (reported as KL to the sampled
        # distribution), which weights every exit by its sampled flux, tail included; the albedo against the row
        # totals (low noise), relative
        loss_k = (-(shape[rows] * logp).sum(1) - entropy[rows]).mean()
        loss_a = (((K0.sum(1) - total[rows]) / total[rows].clamp_min(1e-30)) ** 2).mean()
        # the entry-moment term trains g only (its targets are noisy; through K0 it would bias the albedo)
        loss_g = (((K0.detach()[..., None] * G / 12 - S1[rows]) / d[..., None]) ** 2).mean() * 12
        exits = torch.randperm(A, generator=gen)[:256].to(device)
        exits = exits[valid[exits]]
        P = kernel.profiles(feats[exits])                                           # [m, 3, per]
        loss_p = (((P.permute(0, 2, 1) - prof[exits]) / pden) ** 2).mean()
        loss = loss_k + loss_a + loss_g + loss_p
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(kernel.parameters(), 10.)
        opt.step()
        history.append(dict(step=step, loss=float(loss.detach()), k=float(loss_k.detach()), a=float(loss_a.detach()),
                            g=float(loss_g.detach()),
                            p=float(loss_p.detach()), seconds=time.time() - t0))
        if log is not None and (step % 100 == 0 or step == steps - 1):
            log(history[-1])
    return kernel.eval(), history


def save(kernel, path, meta):
    torch.save(dict(state=kernel.state_dict(), config=kernel.config, meta=meta), path)


def load(path, device="cuda"):
    d = torch.load(path, map_location="cpu", weights_only=False)
    k = ScatterKernel(**d["config"])
    k.load_state_dict(d["state"])
    return k.to(device).eval(), d["meta"]
