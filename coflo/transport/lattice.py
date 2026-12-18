"""Multilinear hat basis for joint spatial and directional flux moments."""

import math

import torch


class HatLattice:
    """Local spatial and angular coordinates occupy four axes on the unit cube."""

    def __init__(self, spatial_nodes, angular_nodes):
        if min(spatial_nodes, angular_nodes) < 2:
            raise ValueError("Each lattice axis requires at least two nodes")
        self.sizes = (spatial_nodes, spatial_nodes, angular_nodes, angular_nodes)
        self.per = math.prod(self.sizes)
        self.stride = tuple(math.prod(self.sizes[axis + 1:]) for axis in range(4))

    def stencil(self, coordinates):
        upper = torch.as_tensor(self.sizes, device=coordinates.device) - 1
        x = coordinates.clamp(0, 1) * upper
        lower = torch.minimum(x.floor().long(), upper - 1)
        fraction = x - lower
        offsets = (torch.arange(16, device=x.device)[:, None] >> torch.arange(4, device=x.device)[None, :]) & 1
        weights = torch.where(offsets.bool(), fraction[:, None, :], 1 - fraction[:, None, :]).prod(-1)
        indices = ((lower[:, None, :] + offsets) * torch.as_tensor(self.stride, device=x.device)).sum(-1)
        return indices, weights

    def node_coordinates(self, *, device=None, dtype=torch.float64):
        axes = [torch.linspace(0, 1, size, device=device, dtype=dtype) for size in self.sizes]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(self.per, 4)

    def splat(self, cell_count, cell, coordinates, flux):
        """Project RGB flux onto hat nodes. Each stencil's weights sum to one."""
        node, weight = self.stencil(coordinates)
        address = (cell[:, None] * self.per + node).reshape(-1)
        out = flux.new_zeros((cell_count * self.per, flux.shape[-1]))
        out.index_add_(0, address, weight.reshape(-1, 1).to(flux.dtype) * flux.repeat_interleave(16, dim=0))
        return out

    def density(self, moments, cell, coordinates):
        """Evaluate the lumped-mass flux density in local coordinate measure."""
        axes = []
        for size in self.sizes:
            axis = moments.new_full((size,), 1 / (size - 1))
            axis[0] *= 0.5
            axis[-1] *= 0.5
            axes.append(axis)
        volume = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).prod(-1).reshape(-1)
        node, weight = self.stencil(coordinates)
        local = moments[cell[:, None] * self.per + node]
        return (local / volume[node][:, :, None] * weight[:, :, None]).sum(1)
