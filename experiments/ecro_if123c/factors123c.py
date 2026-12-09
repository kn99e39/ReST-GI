"""WL123C experiment-local reads of frozen Gen117/ECRO factors."""
import math

import torch
import torch.nn.functional as Fn


def angular_stencil(w, nz, nphi):
    """Bilinear bin-centre hats, periodic azimuth and a ring mean at the pole."""
    z = w[:, 2].clamp(0, 1) * nz
    phi = (torch.atan2(w[:, 1], w[:, 0]) + math.pi) * (nphi / (2 * math.pi))
    az, zz = phi - 0.5, z - 0.5
    ia, iz = az.floor().long(), zz.floor().long()
    s, t = az - ia, zz - iz
    pole = (1 - 2 * (nz - z)).clamp(0, 1)
    bins = torch.stack([iz.clamp(0, nz - 1) * nphi + ia.remainder(nphi),
                        iz.clamp(0, nz - 1) * nphi + (ia + 1).remainder(nphi),
                        (iz + 1).clamp(0, nz - 1) * nphi + ia.remainder(nphi),
                        (iz + 1).clamp(0, nz - 1) * nphi + (ia + 1).remainder(nphi)], -1)
    weights = torch.stack([(1-s)*(1-t), s*(1-t), (1-s)*t, s*t], -1) * (1-pole[:, None])
    return bins, weights, pole


def interpolate(values, bins, weights, pole, nphi):
    """values [queries, NB, channels] or [NB, channels]."""
    if values.ndim == 2:
        values = values.unsqueeze(0).expand(len(bins), -1, -1)
    rows = torch.arange(len(bins), device=bins.device)[:, None]
    return (values[rows, bins] * weights[:, :, None]).sum(1) + values[:, -nphi:].mean(1) * pole[:, None]


def pre_head(model, tok, omega, embedding):
    # First-layer splitting is exactly linear and avoids copying the full token.
    m0 = model.head_a[0]
    d = tok.shape[-1]
    h = Fn.linear(tok, m0.weight[:, :d], None)
    h = h + Fn.linear(torch.cat([omega, embedding], -1), m0.weight[:, d:], m0.bias)
    for layer in list(model.head_a)[1:]:
        h = layer(h)
    return Fn.softplus(h).reshape(-1, 3, model.R)


def ray_reduce(values, model, ns, nb, ka, loc=None):
    """Original ECRO fixed weighted flight. Optional compact inputs share the same ray order."""
    if loc is not None:
        flat = torch.zeros((ns * nb * ka, 3), device=values.device)
        flat[loc] = values
    else:
        flat = values
    return (flat.reshape(ns, nb, ka, 3) * model.rw.reshape(1, nb, ka, 1)).sum(2)


def outgoing(factor, u):
    return (factor * u).sum(-1)


def native_response(f, gs, s):
    return torch.einsum("nmcr,lnmc->lncr", f["c"], s)


def final_outputs(f, gs, u, e1):
    y = torch.einsum("nmcr,lnmc->lncr", f["c"], e1[None])
    g = torch.einsum("ncpr,lncr,n->lcp", f["Q"], u, gs.area)
    y = y + torch.einsum("ncrp,lcp->lncr", f["P"], g)
    b = torch.einsum("ndcr,lncr->lndc", f["a"], y)
    bs = torch.einsum("rsdcq,lrcq->lrsdc", f["a_sub"], y[:, gs.sup]) if "a_sub" in f else None
    bc = torch.einsum("akdcq,lacq->lakdc", f["a_ch"], y[:, gs.act_pid]) if "a_ch" in f else None
    return b, bs, bc


def pre_queries(model, token, f, u, pid, bn, w, nz, nphi, chunk):
    values = []
    for start in range(0, len(pid), chunk):
        sl = slice(start, start + chunk)
        p, b, d = pid[sl], bn[sl], w[sl]
        idx, a, pole = angular_stencil(d, nz, nphi)
        emb = interpolate(model.bin_emb, idx, a, pole, nphi)
        v = outgoing(pre_head(model, token[p], d, emb), u[p])
        values.append(torch.where(d[:, 2:3] > 0, v, outgoing(f["a"][p, b], u[p])))
    return torch.cat(values)


def controls(model, f, u, pid, bn, w, nz, nphi, chunk):
    """Original radiance and two algebraically equal post-head controls."""
    table = torch.einsum("ndcr,ncr->ndc", f["a"], u)
    out = [[], []]
    for start in range(0, len(pid), chunk):
        sl = slice(start, start + chunk)
        p, b, d = pid[sl], bn[sl], w[sl]
        idx, a, pole = angular_stencil(d, nz, nphi)
        post_r = interpolate(table[p], idx, a, pole, nphi)
        n = len(p)
        g = f["a"][p[:, None], idx]
        weighted = (g * a[:, :, None, None]).sum(1) + f["a"][p, -nphi:].mean(1) * pole[:, None, None]
        post_a = outgoing(weighted, u[p]).reshape(n, 3)
        out[0].append(torch.where(d[:, 2:3] > 0, post_r, table[p, b]))
        out[1].append(torch.where(d[:, 2:3] > 0, post_a, table[p, b]))
    return table[pid, bn], torch.cat(out[0]), torch.cat(out[1])


def refined_table(f, model, gs, u):
    d = torch.einsum("rsdcq,rcq->rsdc", f["a_sub"], u[gs.sup])
    ch = torch.einsum("akdcq,acq->akdc", f["a_ch"], u[gs.act_pid])
    return d, ch


def refined_lookup(f, u, pid, bn, sub, child, w, arow, dense_row, tables):
    d, ch = tables
    v0 = outgoing(f["a"][pid, bn], u[pid])
    valid = dense_row[pid] >= 0
    v4 = torch.where(valid[:, None], d[dense_row[pid].clamp_min(0), sub, bn], v0)
    row = arow[pid, sub]
    blend = torch.where(row >= 0, w[pid, sub], 0.0)[:, None]
    return (1 - blend) * v4 + blend * ch[row.clamp_min(0), child, bn]


def tensor_bytes(x):
    return x.numel() * x.element_size()
