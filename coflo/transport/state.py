"""Typed local-coordinate transport state exchanged at a boundary."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoundaryAtoms:
    """Positions, face addresses, travel directions and RGB flux for one domain."""

    position: torch.Tensor
    face: torch.Tensor
    direction: torch.Tensor
    flux: torch.Tensor


@dataclass(frozen=True)
class ExitBatch:
    """Outgoing atoms for one order, zero for exterior reflection. index: the incident atom of every row (None: all incident
    atoms in their order)."""

    atoms: BoundaryAtoms
    order: int
    internal_tir: torch.Tensor | None = None
    index: torch.Tensor | None = None
