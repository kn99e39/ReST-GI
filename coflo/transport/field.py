"""Functional transport fields on surface patches and direction bins.

A field stores RGB flux moments per address (patch, direction bin). ``FunctionalField`` keeps the joint
within-address spatial and angular distribution as multilinear hat moments (``HatLattice``) and evaluates
the lumped-mass density. ``AddressField`` keeps one flux value per address and treats the radiance as uniform
over the patch area and the bin's projected solid angle; it is the scalar address state.

Measure: lattice coordinates (u_p, v_p, zz, pp) are uniform in patch area and in the bin's projected solid
angle (cos(theta) d omega), so radiance is the coordinate density divided by (patch area x projected bin
solid angle), with no division by cos(theta). A carrier whose chart is not uniform in area along u (mesh surfaces with
the linear chart, WL141) gives the masses of the u hat nodes per patch (``carrier.node_mass``); the lumped evaluator
then divides each node moment by its own mass, and draws that are meant uniform in area go through
``carrier.uniform_q``.
"""

import torch

from .lattice import HatLattice
from .moments import _sample_hat


class AddressField:
    """Scalar address state: one RGB flux per (patch, bin)."""

    def __init__(self, carrier, values=None, *, dtype=torch.float32):
        self.carrier = carrier
        cells = carrier.NP * carrier.NB
        self.values = values if values is not None else torch.zeros((cells, 3), dtype=dtype, device=carrier.device)

    def clone_empty(self):
        return type(self)(self.carrier, dtype=self.values.dtype)

    def add(self, patch, bins, q, flux):
        cell = patch * self.carrier.NB + bins
        self.values.index_add_(0, cell, flux.to(self.values.dtype))

    def radiance(self, patch, bins, q):
        cell = patch * self.carrier.NB + bins
        measure = self.carrier.patch_area[patch] * self.carrier.bin_projected[bins]
        return self.values[cell] / measure[:, None].to(self.values.dtype)

    def total(self):
        return self.values.sum(0)

    def sample(self, count, generator):
        """Draw (patch, bin, q, flux) with probability proportional to cell flux; q is uniform in patch area."""
        mass = self.values.sum(1).clamp_min(0)
        patch, bins, q, flux = _draw(mass, count, generator, lambda cell, u: (cell, u), self.values, self.carrier.NB)
        uniform_q = getattr(self.carrier, "uniform_q", None)
        return patch, bins, (q if uniform_q is None or not len(patch) else uniform_q(patch, q)), flux


class FunctionalField:
    """Joint within-address spatial-angular state as hat moments per (patch, bin)."""

    def __init__(self, carrier, spatial_nodes, angular_nodes, values=None, *, dtype=torch.float32):
        self.carrier = carrier
        self.lattice = HatLattice(spatial_nodes, angular_nodes)
        cells = carrier.NP * carrier.NB * self.lattice.per
        self.values = values if values is not None else torch.zeros((cells, 3), dtype=dtype, device=carrier.device)
        axes = []
        for size in self.lattice.sizes:
            axis = torch.full((size,), 1 / (size - 1), dtype=torch.float64, device=carrier.device)
            axis[0] *= .5
            axis[-1] *= .5
            axes.append(axis)
        self._node_volume = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).prod(-1).reshape(-1)

    def clone_empty(self):
        s, a = self.lattice.sizes[0], self.lattice.sizes[2]
        return type(self)(self.carrier, s, a, dtype=self.values.dtype)

    def add(self, patch, bins, q, flux):
        node, weight = self.lattice.stencil(q)
        cell = patch * self.carrier.NB + bins
        address = (cell[:, None] * self.lattice.per + node).reshape(-1)
        contribution = (weight[:, :, None] * flux[:, None, :]).reshape(-1, 3)
        self.values.index_add_(0, address, contribution.to(self.values.dtype))

    def radiance(self, patch, bins, q):
        node, weight = self.lattice.stencil(q)
        cell = patch * self.carrier.NB + bins
        local = self.values[cell[:, None] * self.lattice.per + node].to(torch.float64)
        volume = self._node_volume[node]
        mass = getattr(self.carrier, "node_mass", lambda size: None)(self.lattice.sizes[0])
        if mass is not None:                               # weighted chart: the u node masses of this patch
            size = self.lattice.sizes[0]
            plain = mass.new_full((size,), 1 / (size - 1))
            plain[0] *= .5
            plain[-1] *= .5
            iu = node // self.lattice.stride[0]
            volume = volume * mass[patch[:, None], iu] / plain[iu]
            # a u node without area in its support (the patch holds separate pieces along the chart axis) carries
            # no flux and no surface point has weight on it
            local = torch.where((volume > 0)[:, :, None], local, torch.zeros_like(local))
            volume = torch.where(volume > 0, volume, torch.ones_like(volume))
        density = (local / volume[:, :, None] * weight[:, :, None]).sum(1)
        measure = self.carrier.patch_area[patch] * self.carrier.bin_projected[bins]
        return (density / measure[:, None]).to(self.values.dtype)

    def total(self):
        return self.values.sum(0)

    def sample(self, count, generator):
        """Draw (patch, bin, q, flux) from the lumped hat density, carrying RGB flux."""
        mass = self.values.sum(1).clamp_min(0)
        lattice = self.lattice

        def locate(selected, draws):
            cell = selected // lattice.per
            index = selected % lattice.per
            coordinates = []
            for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
                node = index // stride
                index = index % stride
                coordinates.append(_sample_hat(size, node, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
            return cell, torch.stack(coordinates, -1)

        return _draw(mass, count, generator, locate, self.values, self.carrier.NB, hat=True)

    def draw(self, count, generator, cell_chunk=4096):
        """The distribution of sample() (node probability proportional to its clamped RGB-summed moment) drawn in two
        levels, cell then node within the cell, so no per-node table of the whole state is built. Memory is bounded by
        the chunks; the random stream differs from sample()."""
        values, per, nb = self.values, self.lattice.per, self.carrier.NB
        device = values.device
        cells = values.shape[0] // per
        v = values.view(cells, per, 3)
        cell_mass = torch.empty(cells, dtype=torch.float64, device=device)
        for c0 in range(0, cells, cell_chunk):
            cell_mass[c0:c0 + cell_chunk] = v[c0:c0 + cell_chunk].sum(2).clamp_min(0).sum(1).to(torch.float64)
        total = cell_mass.sum()
        if count == 0 or float(total) <= 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=device), values.new_empty((0, 3))
        cdf = torch.cumsum(cell_mass, 0)
        cdf = cdf / cdf[-1]
        u = torch.rand(count, generator=generator, dtype=torch.float64, device=device)
        cell = torch.searchsorted(cdf, u).clamp(max=cells - 1)
        cell = torch.where(cell_mass[cell] > 0, cell, torch.searchsorted(cdf, cdf.new_full((1,), 1.)).clamp(max=cells - 1))
        node = torch.empty(count, dtype=torch.long, device=device)
        flux = torch.empty(count, 3, dtype=torch.float64, device=device)
        order = torch.argsort(cell)
        uniq, counts = torch.unique_consecutive(cell[order], return_counts=True)
        ends = torch.cumsum(counts, 0)
        for u0 in range(0, len(uniq), cell_chunk):
            uc, cc = uniq[u0:u0 + cell_chunk], counts[u0:u0 + cell_chunk]
            d1 = int(ends[u0 + len(uc) - 1])
            d0 = d1 - int(cc.sum())
            local = v[uc]                                                          # [m, per, 3]
            mass = local.sum(2).clamp_min(0).to(torch.float64)                     # [m, per]
            c = torch.cumsum(mass, 1)
            m = len(uc)
            rows = torch.arange(m, device=device)
            flat = (c / c[:, -1:] + rows[:, None]).reshape(-1)                     # rows stacked into one sorted table
            row = torch.repeat_interleave(rows, cc)
            r = torch.rand(len(row), generator=generator, dtype=torch.float64, device=device) + row
            k = torch.searchsorted(flat, r).clamp(max=m * per - 1) - row * per
            k = k.clamp(0, per - 1)
            k = torch.where(mass[row, k] > 0, k, mass.argmax(1)[row])
            sel = order[d0:d1]
            node[sel] = k
            flux[sel] = local[row, k].to(torch.float64) / mass[row, k][:, None] * (float(total) / count)
        lattice = self.lattice
        draws = torch.rand((count, 8), generator=generator, dtype=torch.float64, device=device)
        index, coordinates = node, []
        for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
            n = index // stride
            index = index % stride
            coordinates.append(_sample_hat(size, n, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
        return cell // nb, cell % nb, torch.stack(coordinates, -1), flux.to(values.dtype)


def _draw(mass, count, generator, locate, values, nb, hat=False):
    device = values.device
    total = mass.sum()
    if count == 0 or float(total) <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=device), values.new_empty((0, 3))
    nonzero = torch.nonzero(mass > 0)[:, 0]
    cdf = torch.cumsum(mass[nonzero].to(torch.float64), 0)
    cdf = cdf / cdf[-1]
    u = torch.rand(count, generator=generator, dtype=torch.float64, device=device)
    selected = nonzero[torch.searchsorted(cdf, u).clamp(max=len(nonzero) - 1)]
    if hat:
        draws = torch.rand((count, 8), generator=generator, dtype=torch.float64, device=device)
        cell, q = locate(selected, draws)
    else:
        cell = selected
        q = torch.rand((count, 4), generator=generator, dtype=torch.float64, device=device)
    flux = values[selected].to(torch.float64) / mass[selected, None].to(torch.float64) * (float(total) / count)
    return cell // nb, cell % nb, q, flux
