"""Functional transport fields on surface patches and direction bins.

A field stores RGB flux moments per address (patch, direction bin). ``FunctionalField`` keeps the joint
within-address spatial and angular distribution as multilinear hat moments (``HatLattice``) and evaluates
the lumped-mass density. ``AddressField`` keeps one flux value per address and treats the radiance as uniform
over the patch area and the bin's projected solid angle; it is the scalar address state.

Measure: lattice coordinates (u_p, v_p, zz, pp) are uniform in patch area and in the bin's projected solid
angle (cos(theta) d omega), so radiance is the coordinate density divided by (patch area x projected bin
solid angle), with no division by cos(theta).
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
        """Draw (patch, bin, q, flux) with probability proportional to cell flux."""
        mass = self.values.sum(1).clamp_min(0)
        return _draw(mass, count, generator, lambda cell, u: (cell, u), self.values, self.carrier.NB)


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
        density = (local / self._node_volume[node][:, :, None] * weight[:, :, None]).sum(1)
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
