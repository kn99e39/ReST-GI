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

from ..physical.interop import index_torch, rng, to_dr3, to_torch3, to_torch_rgb
from ..physical.tracing import medium_walk
from ..transport.field import area_uniform
from ..transport.lattice import HatLattice
from ..transport.medium_nodes import NodeScatterKernel, fit_nodes
from ..transport.medium import (AtomScatterKernel, ScatterKernel, boundary_addresses, boundary_patch_table, atom_features,
                               hat2)
from ..transport.operator import bin_directions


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
        q = area_uniform(carrier, cell // NB, torch.rand((len(cell), 4), generator=gen_t, dtype=torch.float64, device=dev))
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


# ------------------------------------------------------------------------------- atom-level kernel (WL139A, decision 2)
def _entries(carrier, spec_index, patches, count, gen):
    """Entry atoms as atom_walks draws them (patch uniform, point uniform in the patch, direction uniform in projected solid angle) on a mesh in atlas charts, from the pieces of its triangles that a patch is made of: a piece by
    its area, a point in it. The coordinates follow from the address of the point, and not the point from coordinates, which takes a sweep over the patch each time. -> (local patch, bin, q, point, normal, direction)"""
    dev, chart, spec = carrier.device, carrier._charts[spec_index][0], carrier.specs[spec_index]
    corner = chart.t_lift
    area = torch.linalg.norm(torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), dim=1)
    ends = torch.cumsum(area, 0)
    first, last = chart.p_off, chart.p_off + chart.p_cnt - 1
    before = torch.where(first > 0, ends[(first - 1).clamp_min(0)], torch.zeros_like(ends[first]))
    j, r = torch.randint(len(patches), (count,), generator=gen, device=dev), torch.rand((count, 5), generator=gen, dtype=torch.float64, device=dev)
    k = torch.maximum(torch.minimum(torch.searchsorted(ends, before[j] + r[:, 0] * (ends[last] - before)[j], right=True), last[j]), first[j])
    a, b = r[:, 1].sqrt(), r[:, 2]
    x = torch.einsum("nk,nkc->nc", torch.stack((1 - a, a * (1 - b), a * b), 1), corner[k])
    whole = chart.tri_x.view(-1, 3, 3)[chart.t_tri[k]]
    M = torch.as_tensor(carrier.rest_pose(spec.shape_id), dtype=torch.float64, device=dev)
    n = torch.nn.functional.normalize(torch.linalg.cross(whole[:, 1] - whole[:, 0], whole[:, 2] - whole[:, 0]) @ torch.linalg.inv(M[:3, :3]), dim=1)
    s = torch.nn.functional.normalize(torch.linalg.cross(n, torch.where(n[:, :1].abs() > .7, n.new_tensor([[0., 1., 0.]]), n.new_tensor([[1., 0., 0.]])).expand_as(n)), dim=1)
    radius, turn = r[:, 3].sqrt(), 2 * math.pi * r[:, 4]
    w = (radius * torch.cos(turn))[:, None] * s + (radius * torch.sin(turn))[:, None] * torch.linalg.cross(n, s) + (1 - r[:, 3]).sqrt()[:, None] * n
    point = x @ M[:3, :3].T + M[:3, 3]
    patch, bins, q, _ = carrier.address(torch.full((count,), spec_index, dtype=torch.long, device=dev), point, w, chart.t_parent[k])
    return torch.searchsorted(patches, patch.contiguous()).clamp_max(len(patches) - 1), bins, q, point, n, w


def atom_walks(adapter, carrier, spec_index, patches, to_object, count, gen_t, seed, kernels=None):
    """Physical walks from uniform entry atoms on the medium boundary (address uniform, entry point uniform in the
    patch, direction uniform in the bin's projected solid angle, i.e. uniform in projected solid angle overall).
    Returns atom features [n, 9], scattered throughput [n, 3] (0 for unscattered exits, which belong to M_ball) and,
    for scattered exits, the row index, exit local patch, exit bin and exit coordinates. kernels: a KernelScene of the adapter's scene and this carrier, which then follows the walks (KernelScene.wander)."""
    import mitsuba as mi
    dev, NB = carrier.device, carrier.NB
    local_of = torch.full((carrier.NP,), -1, dtype=torch.long, device=dev)
    local_of[patches] = torch.arange(len(patches), device=dev)
    chart = carrier._charts[spec_index][0] if kernels is not None and spec_index in carrier._charts else None
    if getattr(chart, "t_parent", None) is not None and not chart.two_sided and not chart.smooth and chart.G == len(patches):
        j, bins, q, point, nrm, w = _entries(carrier, spec_index, patches, count, gen_t)
    else:
        j = torch.randint(len(patches), (count,), generator=gen_t, device=dev)
        bins = torch.randint(NB, (count,), generator=gen_t, device=dev)
        q = area_uniform(carrier, patches[j], torch.rand((count, 4), generator=gen_t, dtype=torch.float64, device=dev))
        point, nrm, w = carrier.rays(patches[j], bins, q)
    exits = {"measure": False}
    if kernels is not None:
        pe, we, bt, prims = kernels.wander(carrier.specs[spec_index].shape_id, point, -w, seed, adapter.medium["max_collisions"])
        pe, we, bt, ok = pe.double(), we.double(), bt.double(), (prims >= 0) & (bt.sum(1) > 0) & torch.isfinite(bt).all(1)
    else:
        gen = rng(count, seed & 0x7FFFFFFF)
        p_exit, w_exit, b, scattered = medium_walk(adapter, to_dr3(point, mi.Point3f), to_dr3(-w), gen, mi.Bool(True), exits)
        pe, we, bt, prims = to_torch3(p_exit), to_torch3(w_exit), to_torch_rgb(b), index_torch(exits["prim"]) if "prim" in exits else None
        ok = scattered.torch().bool() & (bt.sum(1) > 0) & torch.isfinite(bt).all(1)
    rows = torch.nonzero(ok)[:, 0]
    surface = torch.full((len(rows),), spec_index, dtype=torch.long, device=dev)
    prim = prims[rows].long() if prims is not None else None                    # a mesh boundary: the exit triangle
    pa, ba, qe, _ = carrier.address(surface, pe[rows], we[rows], prim)
    je = local_of[pa]
    good = je >= 0
    rows, je, ba, qe = rows[good], je[good], ba[good], qe[good]
    target = torch.zeros(count, 3, dtype=torch.float32, device=dev)
    target[rows] = bt[rows].to(torch.float32)
    return dict(fa=atom_features(point, nrm, w, to_object), entry=(j, bins, q), target=target, rows=rows, j=je, bin=ba,
                q=qe.to(torch.float32))


def train_atom_kernel(adapter, carrier, spec_index, to_object, *, steps, seed, walks=1 << 22, refresh=500,
                      batch=32768, lr=1e-3, lr_final=1e-5, warmup=200, log=None, device="cuda", kernel_config=None):
    """Fits an AtomScatterKernel to physical walks of the asset in its current pose, by maximum likelihood: each
    scattered walk's exit patch, exit bin and exit nodes (bilinear hat weights of its exit coordinates, i.e. the lattice
    projection) are weighted by its scattered throughput per channel; the albedo is regressed on the per-walk scattered
    throughput. Refreshes draw new walks. Returns (kernel, history)."""
    torch.manual_seed(int(seed))
    patches, table = boundary_patch_table(carrier, spec_index, to_object)
    NB = carrier.NB
    half = torch.full((NB,), .5, dtype=torch.float64, device=device)
    bin_dir = bin_directions(carrier.nz, carrier.nphi, torch.arange(NB, device=device), half, half).to(torch.float32)
    kernel = AtomScatterKernel(nb=NB, **(kernel_config or {})).to(device).train()
    opt = torch.optim.Adam(kernel.parameters(), lr=lr)
    gen_t = torch.Generator(device=device).manual_seed(int(seed))

    def rate(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup)
        return lr_final + .5 * (lr - lr_final) * (1 + math.cos(math.pi * x))

    history, t0 = [], time.time()
    for step in range(steps):
        if step % refresh == 0:
            data = atom_walks(adapter, carrier, spec_index, patches, to_object, walks, gen_t, seed * 1000 + step)
            n_all, n_sc = len(data["fa"]), len(data["rows"])
            scale = data["target"].mean(0).clamp_min(1e-6)                        # [3]
            if step == 0:
                with torch.no_grad():                                           # start at the mean albedo
                    kernel.entry[-1].bias.copy_(torch.log(torch.expm1(scale)))
        for g in opt.param_groups:
            g["lr"] = rate(step)
        ia = torch.randint(n_all, (batch,), generator=gen_t, device=device)
        loss_a = (((kernel.albedo(data["fa"][ia]) - data["target"][ia]) / scale) ** 2).mean()
        isc = torch.randint(n_sc, (batch,), generator=gen_t, device=device)
        r = data["rows"][isc]
        fa, wt = data["fa"][r], data["target"][r] / scale                       # [n, 3] throughput weights
        j, b, q = data["j"][isc], data["bin"][isc], data["q"][isc]
        lp = kernel.patch_logp(fa, table)                                       # [n, m, 3]
        loss_p = -(wt * lp.gather(1, j[:, None, None].expand(-1, 1, 3))[:, 0]).sum(1).mean()
        pf = kernel.pair_features(fa, table[j])
        lb = kernel.bin_logp(pf)                                                # [n, 3, NB]
        loss_b = -(wt * lb.gather(2, b[:, None, None].expand(-1, 3, 1))[..., 0]).sum(1).mean()
        if kernel.config.get("angular_given_spatial"):
            ls = kernel.spatial_logp(pf, bin_dir[b])
            la = kernel.angular_logp(pf, bin_dir[b], q[:, :2], table[j])
        else:
            ls, la = kernel.node_logp(pf, bin_dir[b])
        (si, sw), (ai, aw) = hat2(q[:, :2], 5), hat2(q[:, 2:], 11)
        F = kernel.config.get("spatial_fine", 0)
        if F:                                                                   # exit position cell, iu * F + iv
            ce = (q[:, :2] * F).floor().long().clamp(0, F - 1)
            nll_s = -ls.gather(2, (ce[:, 0] * F + ce[:, 1])[:, None, None].expand(-1, 3, 1))[..., 0]
        else:
            nll_s = -(ls.gather(2, si[:, None].expand(-1, 3, 4)) * sw[:, None]).sum(-1)
        nll_a = -(la.gather(2, ai[:, None].expand(-1, 3, 4)) * aw[:, None]).sum(-1)
        loss_n = (wt * (nll_s + nll_a)).sum(1).mean()
        loss = loss_a + loss_p + loss_b + loss_n
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(kernel.parameters(), 10.)
        opt.step()
        history.append(dict(step=step, loss=float(loss.detach()), a=float(loss_a.detach()), p=float(loss_p.detach()),
                            b=float(loss_b.detach()), n=float(loss_n.detach()), seconds=time.time() - t0))
        if log is not None and (step % 100 == 0 or step == steps - 1):
            log(history[-1])
    return kernel.eval(), history


def train_node_kernel(adapter, carrier, spec_index, *, walks, batch=1 << 20, seed=0, log=None, prior=20., kernels=None):
    """Fits a NodeScatterKernel to `walks` physical walks from uniform entry atoms on the medium boundary. kernels: see atom_walks."""
    eye = torch.eye(4, dtype=torch.float64)
    patches = boundary_patch_table(carrier, spec_index, eye)[0]
    gen = torch.Generator(device=carrier.device).manual_seed(int(seed))
    draw = lambda i: atom_walks(adapter, carrier, spec_index, patches, eye, batch, gen, seed * 1000 + i, kernels)
    return fit_nodes(draw, len(patches), carrier.NB, -(-walks // batch), prior=prior, device=carrier.device, log=log)


def save(kernel, path, meta):
    torch.save(dict(kind=type(kernel).__name__, state=kernel.state_dict(), config=kernel.config, meta=meta), path)


def load(path, device="cuda"):
    d = torch.load(path, map_location="cpu", weights_only=False)
    k = {"AtomScatterKernel": AtomScatterKernel, "NodeScatterKernel": NodeScatterKernel}.get(d.get("kind"), ScatterKernel)(**d["config"])
    k.load_state_dict(d["state"])
    return k.to(device).eval(), d["meta"]
