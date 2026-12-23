"""Per-patch lattice sizes of the functional states, chosen by declared rules (state layout).

The dense state of the canonical framework spends the same lattice on every patch: (7, 7) incident and (5, 11)
outgoing nodes per (patch, direction bin). Two facts make that wasteful on a large scene:

  * the angular detail an intrinsic response can produce, or can resolve in what arrives, is a property of the
    material. A Lambertian surface sends the same radiance in every direction and responds only to the arriving
    flux, so its states carry no angular detail at all; a rough lobe carries little; only a near-mirror needs the
    finest lattice;
  * the spatial detail a patch can hold is bounded by its size. A patch far below the patch size (a rivet, a
    sliver at a cell edge) cannot use five or seven nodes per axis.

A layout therefore gives every patch its own (spatial, angular) node counts per state kind:

  angular   per material group, the smallest counts on a declared ladder whose measured response error is within a
            declared tolerance (``angular_error``): the error is measured on the group's own compiled operator at
            the reference resolution, so it needs no knowledge of the material model;
  spatial   from the patch area and a declared node spacing (``spatial_nodes``).

A patch with several groups takes the largest counts among them. ``StateLayout.uniform`` is the dense layout.
The rules do not look at a scene's lighting or camera.
"""

import math

import numpy as np
import torch

from .field import FunctionalField, PatchLattices

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)            # reference (spatial, angular) node counts of the dense states


# ---------------------------------------------------------------------------------------------- lattice transfer
def _hat(nodes, x):
    """Values [len(x), nodes] of the hat functions of a uniform lattice on [0, 1]."""
    t = np.clip(x, 0, 1)[:, None] * (nodes - 1) - np.arange(nodes)[None, :]
    return np.clip(1 - np.abs(t), 0, None)


def _volume(nodes):
    v = np.full(nodes, 1 / (nodes - 1))
    v[0] *= .5
    v[-1] *= .5
    return v


def transfer_1d(fine, coarse):
    """(R [coarse, fine], P [fine, coarse]) between hat moments of one axis.

    R gives the coarse moments of flux whose fine moments are known: R = G M^-1, with G the integrals of coarse hat
    times fine hat and M the mass matrix of the fine hats, i.e. every coarse hat is replaced by its best
    approximation in the fine space. Where the fine lattice refines the coarse one this is exact (R[j, i] = coarse
    hat j at fine node i, what encoding the same packets on the coarse lattice stores), it is the identity for
    equal lattices, and on any pair of lattices it maps the moments of a constant density to the moments of that
    constant. P gives the fine moments of a coarse state's density sum_j (M_j / volume_j) hat_j. Both conserve the
    total."""
    knots = np.unique(np.concatenate((np.linspace(0, 1, fine), np.linspace(0, 1, coarse))))
    g = np.array([-1, 1]) / math.sqrt(3)                       # two-point Gauss rule: exact for the quadratic products
    mid, half = (knots[1:] + knots[:-1]) / 2, (knots[1:] - knots[:-1]) / 2
    x = (mid[:, None] + half[:, None] * g[None, :]).reshape(-1)
    w = np.repeat(half, 2)
    hf = _hat(fine, x)
    gram = (_hat(coarse, x) * w[:, None]).T @ hf               # [coarse, fine] integrals of hat products
    mass = (hf * w[:, None]).T @ hf                            # [fine, fine]
    r = np.ascontiguousarray(np.linalg.solve(mass, gram.T).T)
    r[np.abs(r) < 1e-13] = 0.0
    return r, gram.T / _volume(coarse)[None, :]


def restrict_positive_1d(fine, coarse):
    """[coarse, fine] restriction without negative weights, for quantities that must stay non-negative (the
    generator's node modes): the exact restriction where the fine lattice refines the coarse one; otherwise the hat
    products G / volume_fine, which also conserve the total and keep a constant density, at the price of a blur of
    one fine node."""
    r, _ = transfer_1d(fine, coarse)
    if (r >= 0).all():
        return r
    knots = np.unique(np.concatenate((np.linspace(0, 1, fine), np.linspace(0, 1, coarse))))
    g = np.array([-1, 1]) / math.sqrt(3)
    mid, half = (knots[1:] + knots[:-1]) / 2, (knots[1:] - knots[:-1]) / 2
    x = (mid[:, None] + half[:, None] * g[None, :]).reshape(-1)
    w = np.repeat(half, 2)
    return ((_hat(coarse, x) * w[:, None]).T @ _hat(fine, x)) / _volume(fine)[None, :]


def transfer(fine, coarse, device=None):
    """(R [coarse^2, fine^2], P [fine^2, coarse^2]) for the two angular axes of a bin (node = az * A + ap)."""
    r, p = transfer_1d(fine, coarse)
    return (torch.as_tensor(np.kron(r, r), dtype=DT, device=device), torch.as_tensor(np.kron(p, p), dtype=DT, device=device))


def _gram_1d(fine, coarse):
    """Exact integrals over one axis of products of lumped densities, as [fine, fine] forms on fine moments:
    (fine x fine, fine x coarse reading, coarse reading x coarse reading), where the coarse reading is the density
    of the moments R m on the coarse lattice."""
    knots = np.unique(np.concatenate((np.linspace(0, 1, fine), np.linspace(0, 1, coarse))))
    g = np.array([-1, 1]) / math.sqrt(3)
    mid, half = (knots[1:] + knots[:-1]) / 2, (knots[1:] - knots[:-1]) / 2
    x = (mid[:, None] + half[:, None] * g[None, :]).reshape(-1)
    w = np.repeat(half, 2)
    ef = _hat(fine, x) / _volume(fine)[None, :]                         # density at x per unit fine moment
    r, _ = transfer_1d(fine, coarse)
    ec = (_hat(coarse, x) / _volume(coarse)[None, :]) @ r               # density at x of the restricted moments
    return (ef * w[:, None]).T @ ef, (ef * w[:, None]).T @ ec, (ec * w[:, None]).T @ ec


def density_gram(fine, coarse=None, device=None):
    """[fine^2, fine^2] quadratic form of fine angular moments of one bin: the integral over the bin's coordinates of
    the squared lumped density (coarse None), or of the squared difference between that density and the density
    read from the same flux encoded on the coarse lattice."""
    a, b, c = _gram_1d(fine, coarse or fine)
    if coarse is None:
        m = np.kron(a, a)
    else:
        m = np.kron(a, a) - np.kron(b, b) - np.kron(b.T, b.T) + np.kron(c, c)
    return torch.as_tensor(m, dtype=DT, device=device)


def _node_measure(carrier, nodes):
    """Projected solid angle of every (bin, angular node) [NB, nodes^2]: bin measure times node volume."""
    v = torch.as_tensor(_volume(nodes), dtype=DT, device=carrier.device)
    return carrier.bin_projected[:, None] * torch.outer(v, v).reshape(1, -1)


def angular_error(carrier, K1, K2, a_in, a_out, side, nodes):
    """Relative response error of a group when one side of its states keeps only ``nodes`` angular nodes per bin axis.

    K1, K2 [3, NB * a_out^2, NB * a_in^2]: two independent compilations of the group's operator at the reference
    resolution. side 'out': the outgoing state is encoded on the coarse lattice; the error is the difference between
    the radiance read from it and from the reference state. side 'in': the incident state is encoded on the coarse
    lattice and answered by the operator compiled there (K P); the error is the change of the outgoing radiance,
    K (I - P R). Both are root mean squares over projected solid angle, relative to the root mean square outgoing
    radiance of the response, for an incident radiance without angular structure (independent node values). The
    product of the two independent compilations removes their sampling noise from both sums; a negative estimate
    (noise) is reported as zero. Returns (error, numerator, denominator)."""
    NB, dev = carrier.NB, carrier.device
    fo, fi = a_out * a_out, a_in * a_in
    measure_in = _node_measure(carrier, a_in)                              # [NB, fi]
    bin_weight = 1.0 / carrier.bin_projected                               # radiance^2 over projected solid angle
    G = density_gram(a_out, None, dev)
    num = den = 0.0
    if side == "out":
        D = density_gram(a_out, nodes, dev) if nodes < a_out else None
    else:
        R, P = transfer(a_in, nodes, dev)
        drop = torch.eye(fi, dtype=DT, device=dev) - P @ R if nodes < a_in else None
    for c in range(3):
        k1 = K1[c].to(DT).view(NB, fo, NB, fi) * measure_in[None, None]    # response to unit-variance radiance nodes
        k2 = K2[c].to(DT).view(NB, fo, NB, fi) * measure_in[None, None]
        den += float(torch.einsum("b,bxji,xy,byji->", bin_weight, k1, G, k2))
        if side == "out" and D is not None:
            num += float(torch.einsum("b,bxji,xy,byji->", bin_weight, k1, D, k2))
        elif side == "in" and drop is not None:
            d1 = (K1[c].to(DT).view(NB, fo, NB, fi) @ drop) * measure_in[None, None]
            d2 = (K2[c].to(DT).view(NB, fo, NB, fi) @ drop) * measure_in[None, None]
            num += float(torch.einsum("b,bxji,xy,byji->", bin_weight, d1, G, d2))
    error = math.sqrt(max(num, 0.0) / den) if den > 0 else 0.0
    return error, num, den


def choose_angular(carrier, K1, K2, a_in, a_out, tolerance, ladder_in=(2, 3, 5, 7), ladder_out=(2, 3, 5, 7, 11)):
    """Smallest angular node counts of a group within the tolerance on each side: ((nodes_in, nodes_out), table)."""
    table, chosen = {}, []
    for side, ladder, fine in (("in", ladder_in, a_in), ("out", ladder_out, a_out)):
        pick = fine
        for nodes in sorted(n for n in ladder if n <= fine):
            error, _, _ = angular_error(carrier, K1, K2, a_in, a_out, side, nodes)
            table[f"{side}_{nodes}"] = error
            if error <= tolerance and nodes < pick:
                pick = nodes
        chosen.append(pick)
    return tuple(chosen), table


def spatial_nodes(area, spacing, low, high):
    """Spatial nodes per axis of patches from their area: nodes are ``spacing`` apart on a square patch of that area,
    between ``low`` and ``high`` nodes."""
    side = torch.sqrt(torch.as_tensor(area, dtype=DT))
    return (torch.ceil(side / spacing - 1e-9).long() + 1).clamp(low, high)


# ---------------------------------------------------------------------------------------------- layout
class StateLayout:
    """Lattice sizes of the incident and outgoing states of every patch."""

    def __init__(self, carrier, incident=None, outgoing=None, rule=None, storage=None):
        self.carrier = carrier
        self.incident, self.outgoing = incident, outgoing        # PatchLattices, or None for the dense reference
        self.rule = dict(rule or {})
        self.storage = storage          # None: states on the carrier's device; 'host': host-resident (streamed) states

    @classmethod
    def uniform(cls, carrier):
        return cls(carrier, rule=dict(kind="uniform", incident=INCIDENT, outgoing=OUTGOING))

    @classmethod
    def from_groups(cls, carrier, patch_groups, group_nodes, *, patch_size, spacing_in=None, spacing_out=None,
                    fixed=None, rule=None):
        """patch_groups: list (one per group) of (group, patches tensor) that the group covers; group_nodes:
        {group: (angular nodes in, angular nodes out)}. Spatial nodes follow the patch area with node spacings
        patch_size / 6 (incident) and patch_size / 4 (outgoing) unless given, which gives a full patch the
        reference 7 and 5 nodes. fixed: patches that keep the reference lattices (domain boundaries)."""
        dev = carrier.device
        a_in = torch.full((carrier.NP,), 2, dtype=torch.long, device=dev)
        a_out = torch.full((carrier.NP,), 2, dtype=torch.long, device=dev)
        for g, patches in patch_groups:
            if g in group_nodes:
                a_in[patches] = torch.maximum(a_in[patches], torch.tensor(group_nodes[g][0], device=dev))
                a_out[patches] = torch.maximum(a_out[patches], torch.tensor(group_nodes[g][1], device=dev))
        spacing_in = spacing_in or patch_size / (INCIDENT[0] - 1)
        spacing_out = spacing_out or patch_size / (OUTGOING[0] - 1)
        s_in = spatial_nodes(carrier.patch_area, spacing_in, 2, INCIDENT[0]).to(dev)
        s_out = spatial_nodes(carrier.patch_area, spacing_out, 2, OUTGOING[0]).to(dev)
        if fixed is not None and len(fixed):
            s_in[fixed], a_in[fixed], s_out[fixed], a_out[fixed] = INCIDENT[0], INCIDENT[1], OUTGOING[0], OUTGOING[1]
        info = dict(kind="groups", patch_size=patch_size, spacing_in=spacing_in, spacing_out=spacing_out,
                    group_nodes={str(k): list(v) for k, v in group_nodes.items()})
        info.update(rule or {})
        return cls(carrier, PatchLattices(carrier, s_in, a_in), PatchLattices(carrier, s_out, a_out), info)

    def incident_field(self, values=None):
        if self.incident is None:
            return FunctionalField(self.carrier, *INCIDENT, values=None if values is None else values[0], storage=self.storage)
        return FunctionalField(self.carrier, values=values, lattices=self.incident, storage=self.storage)

    def outgoing_field(self, values=None):
        if self.outgoing is None:
            return FunctionalField(self.carrier, *OUTGOING, values=None if values is None else values[0], storage=self.storage)
        return FunctionalField(self.carrier, values=values, lattices=self.outgoing, storage=self.storage)

    def sizes(self):
        """Per patch (s_in, a_in, s_out, a_out) [NP, 4]."""
        full = lambda v: torch.full((self.carrier.NP,), v, dtype=torch.long, device=self.carrier.device)
        i = (full(INCIDENT[0]), full(INCIDENT[1])) if self.incident is None else (self.incident.spatial, self.incident.angular)
        o = (full(OUTGOING[0]), full(OUTGOING[1])) if self.outgoing is None else (self.outgoing.spatial, self.outgoing.angular)
        return torch.stack((i[0], i[1], o[0], o[1]), 1)

    def spatial_classes(self):
        """[(s_in, s_out, patches)] for the distinct spatial node pairs."""
        z = self.sizes()
        pairs, inverse = torch.unique(z[:, [0, 2]], dim=0, return_inverse=True)
        return [(int(p[0]), int(p[1]), torch.nonzero(inverse == k)[:, 0]) for k, p in enumerate(pairs.tolist())]

    def nbytes(self):
        """(incident bytes, outgoing bytes) of one float32 state each."""
        z, nb = self.sizes(), self.carrier.NB
        return (int((z[:, 0] ** 2 * z[:, 1] ** 2).sum()) * nb * 12, int((z[:, 2] ** 2 * z[:, 3] ** 2).sum()) * nb * 12)

    def describe(self):
        z = self.sizes()
        pairs, counts = torch.unique(z, dim=0, return_counts=True)
        i, o = self.nbytes()
        dense = self.carrier.NP * self.carrier.NB * 12
        return dict(rule=self.rule, patches=self.carrier.NP, incident_bytes=i, outgoing_bytes=o,
                    dense_incident_bytes=dense * INCIDENT[0] ** 2 * INCIDENT[1] ** 2,
                    dense_outgoing_bytes=dense * OUTGOING[0] ** 2 * OUTGOING[1] ** 2,
                    classes=[dict(s_in=p[0], a_in=p[1], s_out=p[2], a_out=p[3], patches=int(c))
                             for p, c in zip(pairs.tolist(), counts.tolist())])


def needed_operators(layout, spatial):
    """The (group, a_in, a_out) operators that a response on this layout applies: for every spatial block of a surface
    group, the distinct angular node pairs of its patches."""
    z = layout.sizes()
    need = set()
    for g, patches, _, _, _ in spatial.blocks:
        if g >= 0:
            need.update((g, int(a), int(b)) for a, b in torch.unique(z[patches][:, [1, 3]], dim=0).tolist())
    return sorted(need)
