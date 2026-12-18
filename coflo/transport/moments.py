"""Project and resample joint boundary-space and direction moments."""

import torch

from .state import BoundaryAtoms


def _sample_hat(size, node, u1, u2):
    step = 1.0 / (size - 1)
    center = node.to(u1.dtype) * step
    offset = u1 - u2
    coordinate = torch.where(
        node == 0, step * offset.abs(),
        torch.where(node == size - 1, 1 - step * offset.abs(), center + step * offset),
    )
    return coordinate.clamp(0, 1)


def encode_moments(ports, lattice, atoms, *, direction_bins, side, chunk=1 << 19):
    """Project atoms pointing away from the boundary into the declared port side."""
    if direction_bins <= 0 or chunk <= 0:
        raise ValueError("direction_bins and chunk must be positive")
    moments = None
    for start in range(0, max(len(atoms.position), 1), chunk):
        lanes = slice(start, start + chunk)
        patch, direction, coords, _ = ports.coords(
            atoms.position[lanes], atoms.face[lanes], atoms.direction[lanes], side,
        )
        block = lattice.splat(ports.NP * direction_bins, patch * direction_bins + direction, coords, atoms.flux[lanes])
        moments = block if moments is None else moments.add_(block)
    return moments


def decode_moments(ports, lattice, moments, count, generator, *, direction_bins, side):
    """Draw atoms from the joint hat density with the corresponding RGB flux."""
    if direction_bins <= 0 or count < 0:
        raise ValueError("direction_bins must be positive and count nonnegative")
    mass = moments.sum(1)
    total = mass.sum()
    if count == 0 or float(total) <= 0:
        vectors = moments.new_empty((0, 3))
        return BoundaryAtoms(vectors, torch.empty(0, dtype=torch.long, device=moments.device), vectors, vectors)

    nonzero = torch.nonzero(mass > 0)[:, 0]
    cdf = torch.cumsum(mass[nonzero], 0)
    cdf = cdf / cdf[-1]
    probability = torch.rand(count, generator=generator, dtype=moments.dtype, device=moments.device)
    selected = nonzero[torch.searchsorted(cdf, probability).clamp(max=len(nonzero) - 1)]
    cell = selected // lattice.per
    index = selected % lattice.per
    draws = torch.rand((count, 8), generator=generator, dtype=moments.dtype, device=moments.device)
    coordinates = []
    for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
        node = index // stride
        index = index % stride
        coordinates.append(_sample_hat(size, node, draws[:, 2 * axis], draws[:, 2 * axis + 1]))

    position, face, direction = ports.rays(cell // direction_bins, cell % direction_bins, torch.stack(coordinates, -1), side)
    flux = moments[selected] / mass[selected, None] * (total / count)
    return BoundaryAtoms(position, face, direction, flux)
