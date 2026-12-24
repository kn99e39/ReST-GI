"""Coupling of functional states through a link relation: incident = C outgoing without tracing rays.

Status: introduced by WL145 as a candidate for the coupling C of ``coflo.transport.compose``; the traced coupling
(``coflo.transport.coupling.couple``) stays the default until the owner adopts this one.

Every entry of the relation (``coflo.transport.links``, built with ``angles=True``) joins a receiver element and the
receiver bin b its footprint falls into with a sender element and the sender bin its direction leaves through:

  flux into (p, b)  +=  area(p) x projected(b) x coef x L                     L: outgoing radiance of the sender element

L is the outgoing state's lumped radiance averaged over the sender element's cell of the patch, at the direction's
place inside the sender bin. The flux is spread uniformly over the receiver element's cell of the patch and over the
footprint's box inside the receiver bin (uniform in area and in projected solid angle, the measure of the state's
coordinates), and projected onto the incident state's hat nodes. A point deposit would leave nodes of the incident
state empty where the receiver elements are coarser than its nodes.

Limits of this version: analytic carrier surfaces with uniform charts (no per-node chart masses); the outgoing
radiance is taken at one direction per link, so a receiver element that is large as seen from the sender does not
resolve a narrow outgoing lobe; domain boundaries with ray interfaces and exit rays are not handled.
"""

import torch

from .field import FunctionalField


def hat_means(lo, hi, n):
    """Mean over [lo, hi] (inside [0, 1]) of each of the n hat functions on [0, 1], [N, n]; the hats' values at the
    point where hi == lo. Each row sums to one."""
    d = 1.0 / (n - 1)
    x = torch.arange(n, device=lo.device, dtype=lo.dtype) * d

    def integral(v):
        t = ((v[:, None] - x[None]) / d).clamp(-1, 1)
        return d * torch.where(t <= 0, .5 * (t + 1) ** 2, .5 + t - .5 * t * t)

    width = hi - lo
    box = (integral(hi) - integral(lo)) / width.clamp_min(1e-12)[:, None]
    point = (1 - ((lo + hi)[:, None] / 2 - x[None]).abs() / d).clamp_min(0)
    return torch.where((width > 1e-6)[:, None], box, point)


def cell_means(level, n, device):
    """Mean of the n x n spatial hats over each cell of a patch at a level: [4^level, n, n], cells in (i, j) order."""
    m = 1 << level
    edge = torch.arange(m + 1, device=device, dtype=torch.float64) / m
    w = hat_means(edge[:-1], edge[1:], n)                                        # [m, n]
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(m * m, n, n).float()


class LinkCoupling:
    """C of one carrier pose from a link relation with angle data; follows the relation through its updates."""

    def __init__(self, relation):
        if not getattr(relation, "angles", False):
            raise ValueError("the relation must be built with angles=True")
        self.rel, self.car = relation, relation.car

    def radiance(self, outgoing, chunk=1 << 20):
        """Outgoing radiance of every entry's sender element towards its receiver, [entries, 3]."""
        rel, car = self.rel, self.car
        S, A = outgoing.lattice.sizes[0], outgoing.lattice.sizes[2]
        if getattr(car, "node_mass", lambda size: None)(S) is not None:
            raise NotImplementedError("charts with per-node masses")
        cells = car.NP * car.NB
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(cells).float()
        volume = outgoing._node_volume.float().view(1, S * S, A * A, 1)
        node = outgoing.values.view(cells, S * S, A * A, 3) / (volume * measure[:, None, None, None])   # radiance at the nodes
        coarse = [l for l in range(8) if (1 << l) < S - 1]                       # cells wider than the node spacing
        table = {l: torch.einsum("cs,qsax->qcax", cell_means(l, S, car.device).view(-1, S * S), node) for l in coarse}
        out = torch.empty((len(rel.col), 3), dtype=torch.float32, device=car.device)
        pair = lambda v: torch.stack((1 - v, v), -1)
        for c0 in range(0, len(rel.col), chunk):
            sl_ = slice(c0, c0 + chunk)
            col, wy, ang = rel.col[sl_], rel.wy[sl_], rel.ang[sl_]
            level = ang[:, 6].long()
            uy, vy = wy[:, 2] + wy[:, 3], wy[:, 1] + wy[:, 3]                    # centre of the sender cell in the patch
            x = ang[:, 4:6].clamp(0, 1) * (A - 1)
            lower = torch.minimum(x.floor().long(), torch.full_like(x, A - 2, dtype=torch.long))
            f = x - lower
            wa = (pair(f[:, 0])[:, :, None] * pair(f[:, 1])[:, None, :]).reshape(-1, 4)
            ia = ((lower[:, 0, None] + torch.tensor([0, 0, 1, 1], device=x.device)) * A
                  + lower[:, 1, None] + torch.tensor([0, 1, 0, 1], device=x.device))            # [n, 4] angular nodes
            value = torch.zeros((len(col), 3), dtype=torch.float32, device=car.device)
            for l in coarse:                                                     # mean over the cell, from the table
                m = torch.nonzero(level == l)[:, 0]
                if len(m):
                    n = 1 << l
                    cell = (uy[m] * n).floor().long().clamp(0, n - 1) * n + (vy[m] * n).floor().long().clamp(0, n - 1)
                    value[m] = (table[l][col[m, None], cell[:, None], ia[m]] * wa[m, :, None]).sum(1)
            m = torch.nonzero(level > (coarse[-1] if coarse else -1))[:, 0]      # inside one node interval: the centre
            if len(m):
                xs = torch.stack((uy[m], vy[m]), -1).clamp(0, 1) * (S - 1)
                ls = torch.minimum(xs.floor().long(), torch.full_like(xs, S - 2, dtype=torch.long))
                fs = xs - ls
                ws = (pair(fs[:, 0])[:, :, None] * pair(fs[:, 1])[:, None, :]).reshape(-1, 4)
                js = ((ls[:, 0, None] + torch.tensor([0, 0, 1, 1], device=xs.device)) * S
                      + ls[:, 1, None] + torch.tensor([0, 1, 0, 1], device=xs.device))          # [n, 4] spatial nodes
                got = node[col[m, None, None], js[:, :, None], ia[m][:, None, :]]                 # [n, 4, 4, 3]
                value[m] = (got * (ws[:, :, None] * wa[m][:, None, :])[..., None]).sum((1, 2))
            out[sl_] = value
        return out

    def apply(self, outgoing, incident=None, chunk=1 << 18):
        """incident += C outgoing (a new incident (7, 7) state without ``incident``)."""
        rel, car = self.rel, self.car
        if incident is None:
            incident = FunctionalField(car, 7, 7)
        S, A = incident.lattice.sizes[0], incident.lattice.sizes[2]
        cells, NB = car.NP * car.NB, car.NB
        L = self.radiance(outgoing)
        flux = (car.patch_area[rel.row // NB] * car.bin_projected[rel.row % NB]).float()[:, None] * rel.coef[:, None] * L
        level, ri, rj = rel.cell >> 16, (rel.cell >> 8) & 255, rel.cell & 255
        levels = torch.unique(level).tolist()
        base, count = {}, 0
        for l in levels:
            base[l], count = count, count + (1 << (2 * l))
        offset = torch.zeros(max(levels) + 1, dtype=torch.long, device=car.device)
        for l in levels:
            offset[l] = base[l]
        cid = offset[level.long()] + (ri.long() << level.long()) + rj.long()
        part = torch.zeros((cells * count * A * A, 3), dtype=torch.float32, device=car.device)       # per receiver cell
        step = torch.arange(A * A, device=car.device)
        for c0 in range(0, len(flux), chunk):
            sl_ = slice(c0, c0 + chunk)
            ang = rel.ang[sl_].double()
            wz = hat_means((ang[:, 0] - ang[:, 1]).clamp(0, 1), (ang[:, 0] + ang[:, 1]).clamp(0, 1), A)
            wp = hat_means((ang[:, 2] - ang[:, 3]).clamp(0, 1), (ang[:, 2] + ang[:, 3]).clamp(0, 1), A)
            w = (wz[:, :, None] * wp[:, None, :]).reshape(-1, A * A).float()
            at = ((rel.row[sl_] * count + cid[sl_]) * (A * A))[:, None] + step[None]
            part.index_add_(0, at.reshape(-1), (w[:, :, None] * flux[sl_][:, None, :]).reshape(-1, 3))
        part = part.view(cells, count, A * A, 3)
        out = incident.values.view(cells, S * S, A * A, 3)
        for l in levels:                                                         # cells -> the spatial nodes they cover
            R = cell_means(l, S, car.device).view(-1, S * S)
            out += torch.einsum("cs,qcax->qsax", R, part[:, base[l]:base[l] + (1 << (2 * l))]).to(out.dtype)
        return incident
