"""The compiled intrinsic responses of a scene at the resolution of relation cells (coflo.transport.cell_relation).

The operators of a state layout act on hat moments: K [3, NB a_out^2, NB a_in^2] on the angular nodes of every bin, W on the
spatial nodes. Between cells the same response is

  leaving flux(place, o) = w(place) sum_i R[o, i] arriving flux(place, i)

R[o, i] is K read between direction cells: light that arrives uniformly over cell i, deposited on the incident hats, answered by
K, and the part of the outgoing density that lies in cell o. w(place) is the material's own scale (texture) averaged over the
spatial cell. A response is local in place, so no light moves between the spatial cells of a patch.
"""

import torch

from .layout import _volume
from .operator import hat_cell_means, operator_for

DT = torch.float64


def _pairs(m):
    """Products of a one-axis map [n, c] over the two axes of a square: [n^2, c^2]."""
    return torch.einsum("ix,jy->ijxy", m, m).reshape(m.shape[0] ** 2, m.shape[1] ** 2)


def hats_of_cells(nodes, parts, device):
    """[nodes^2, parts^2] share of the flux of a uniformly filled cell that each hat node receives."""
    return _pairs(hat_cell_means(nodes, parts, device))


def cells_of_hats(nodes, parts, device):
    """[parts^2, nodes^2] share of a node's lumped density that lies in each cell (columns sum to one)."""
    v = torch.as_tensor(_volume(nodes), dtype=DT, device=device)
    return hats_of_cells(nodes, parts, device).T / parts ** 2 / torch.outer(v, v).reshape(1, -1)


class CellField:
    """A state held as one flux per cell: packets are added like to a FunctionalField (add, divide_)."""

    def __init__(self, carrier, cells):
        self.carrier, self.cells = carrier, cells
        self.values = torch.zeros((carrier.NP * cells.count, 3), dtype=torch.float32, device=carrier.device)

    def add(self, patch, bins, q, flux):
        self.values.index_add_(0, patch * self.cells.count + self.cells.index(bins, q), flux.to(torch.float32))

    def divide_(self, value):
        self.values /= value
        return self

    def total(self):
        return self.values.sum(0)

    def flux(self):
        """[P, cells, 3]"""
        return self.values.view(self.carrier.NP, self.cells.count, 3)


def cell_flux(field, cells):
    """[P, cells, 3] flux of a state (incident or outgoing) in every cell, from its lumped density."""
    car = field.carrier
    out = torch.zeros(car.NP, cells.count, 3, dtype=torch.float32, device=car.device)
    field.flush()
    for part in field.parts:
        s, a = part.lattice.sizes[0], part.lattice.sizes[2]
        S, A = cells_of_hats(s, cells.space, car.device).float(), cells_of_hats(a, cells.angle, car.device).float()
        view = part.values.view(part.count, car.NB, s * s, a * a, 3)
        step = max(1, (1 << 28) // (car.NB * part.lattice.per * 12))
        for p0 in range(0, part.count, step):
            x = torch.einsum("xs,pbsac,ya->pxbyc", S, view[p0:p0 + step].to(car.device, torch.float32), A)
            rows = slice(p0, p0 + len(x)) if part.patches is None else part.patches[p0:p0 + len(x)]
            out[rows] = x.reshape(len(x), cells.count, 3)
    return out


class CellResponse:
    """Per operator of the scene ("unit") R [3, directions, directions]; per unit its patches and their weights w
    (blocks: [(unit, patches [n], w [n, places, 3])]; a patch with several materials is in several blocks)."""

    def __init__(self, operators, spatial, layout, cells):
        dev = layout.carrier.device
        self.cells, NB = cells, layout.carrier.NB
        z, units, R, found = layout.sizes(), {}, [], []
        for g, patches, W, s_in, s_out in spatial.blocks:                   # W [n, 3, s_out^2, s_in^2]
            if g < 0:                                                       # domain boundaries have no surface operator
                continue
            w = torch.einsum("ncoi,ix->nxc", W.to(DT), hats_of_cells(s_in, cells.space, dev)).float()      # [n, places, 3]
            for a_in, a_out in torch.unique(z[patches][:, [1, 3]], dim=0).tolist():
                key = (g, a_in, a_out)
                if key not in units:
                    units[key] = len(R)
                    K = operator_for(operators, g, a_in, a_out, NB, dev).to(DT).view(3, NB, a_out ** 2, NB, a_in ** 2)
                    R.append(torch.einsum("xo,cboai,iy->cbxay", cells_of_hats(a_out, cells.angle, dev), K,
                                          hats_of_cells(a_in, cells.angle, dev)).reshape(3, cells.directions, cells.directions).float())
                    found.append([])
                sel = torch.nonzero((z[patches][:, 1] == a_in) & (z[patches][:, 3] == a_out))[:, 0]
                found[units[key]].append((patches[sel], w[sel]))
        self.R, self.units = torch.stack(R), list(units)
        self.blocks = [(k, torch.cat([p for p, _ in v]), torch.cat([w for _, w in v])) for k, v in enumerate(found)]
