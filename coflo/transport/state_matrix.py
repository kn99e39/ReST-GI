"""A map from the incident to the outgoing state of an object, drawn once and kept as a sparse matrix.

For light that comes out of an object ray by ray: it enters at a point of the boundary in a direction, and comes out again at a
point in a direction. On the boundary's own coordinates, which move with the object, this map is always the same, so the paths
that a sampled operator draws anew for every state are followed once here, and what became of them is a matrix between the
nodes of the two states:

  a path      starts at a node of the incident lattice (point and direction drawn from the node's hats) and comes out in one
              place, with what it carries there
  its entries ``ends`` of the 16 nodes of the outgoing lattice around that place, drawn in proportion to the hats' weights
  applied     out[end] += share * in[start]: a kernel goes through the outgoing nodes that have entries (state_matrix.cu)

The choices are free of bias: the expectation of the matrix is the map. Every node of the incident state has the same
number of paths (or every second, .. node, where a boundary has more nodes than ``most`` entries allow), so no part of the
light is left to chance, only where it comes out. The same entries serve every build, so an edit does not change their noise:
what an edit leaves as it was stays as it was.

Used for dielectric objects (coflo.transport.domain_factor) and for the light that crosses a medium without a collision
(coflo.transport.medium_factor).
"""

from pathlib import Path

import torch

from ..physical.cuda_kernel import Program, run_of
from .delta_chains import _lattice

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)            # (spatial, angular) nodes of the states


def patch_rows(field, patches):
    """The rows of these patches in a state, [len(patches), NB, per, 3]: the state's own memory where they lie together
    (then the second value is True), else a copy."""
    view, rows, _ = field.rows(patches)
    first = run_of(rows)
    return (view[rows], False) if first is None else (view[first:first + len(rows)], True)


def _around(node, size, number):
    """Places in [0, 1] drawn from the hat functions of the nodes [n] of an axis with ``size`` nodes."""
    t = torch.where(number < .5, torch.sqrt(2 * number) - 1, 1 - torch.sqrt((2 * (1 - number)).clamp_min(0)))
    t = torch.where(node == 0, t.abs(), torch.where(node == size - 1, -t.abs(), t))
    return ((node + t) / (size - 1)).clamp(0, 1)


class StateMatrix:
    """A map from the incident to the outgoing state of an object's patches, in drawn entries (see the module text)."""

    @torch.no_grad()
    def __init__(self, car, patches, follow, *, each=2., ends=2, most=1 << 25, least=0., seed=1, chunk=1 << 19, nodes=(INCIDENT, OUTGOING), by_direction=False):
        """follow(point, travel, number, gen) -> (which [m], (patch, bins, q) [m], flux [m, 3]): of world rays that arrive at the
        boundary with one unit of flux the ones that come out again, where, and what they carry; number: one in [0, 1) for each
        ray, for a choice among its exits. each: paths for a node of the incident state; ends: entries of a path (a power of
        two); most: entries in all. least: a path that carries less goes on with a probability in proportion to what it carries,
        and then carries this much. nodes: (spatial, angular) nodes of the two states. by_direction: the order of a patch's nodes in both. Those of the
        functional states (False): bin, spatial node, direction node; of the numbers of a split state (coflo.transport.lobes.Nodes): bin, direction node, spatial node."""
        self.car, self.patches, self.run = car, patches, Program(Path(__file__).with_suffix(".cu"))
        P, dev = len(patches), car.device
        (S, A), (So, Ao) = nodes

        def place(cell, spot, angle, spots, angles):
            return (cell * angles + angle) * spots + spot if by_direction else (cell * spots + spot) * angles + angle
        nodes = P * car.NB * S * S * A * A
        n = max(1, min(int(round(each * nodes)), int(most) // ends))
        self.nodes, self.paths, self.ends = nodes, n, int(ends)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        step = torch.tensor(_lattice(6), device=dev)
        shift = torch.randint(0, 1 << 32, (6,), device=dev, generator=gen)
        row = torch.full((car.NP,), -1, dtype=torch.long, device=dev)
        row[self.patches] = torch.arange(P, device=dev)
        size, starts, exits, shares = torch.tensor([So, So, Ao, Ao], device=dev), [], [], []
        for a in range(0, n, chunk):
            k = torch.arange(a, min(a + chunk, n), device=dev)
            number = ((k[:, None] * step + shift) & 0xffffffff).to(DT) / 2 ** 32
            at = k if n == nodes else ((k + number[:, 4]) * (nodes / n)).long().clamp_max(nodes - 1)
            cell, node = at // (S * S * A * A), at % (S * S * A * A)
            digits = node // (S * A * A), node // (A * A) % S, node // A % A, node % A
            q = torch.stack([_around(d, size, number[:, i]) for i, (d, size) in enumerate(zip(digits, (S, S, A, A)))], 1)
            point, _, away = car.rays(self.patches[cell // car.NB], cell % car.NB, q)
            which, (patch, bins, q), flux = follow(point, -away, number[:, 5].clone(), gen)
            number = torch.rand((len(k), 5), dtype=q.dtype, device=dev, generator=gen)[which]       # drawn for all, so that a path's numbers do not hang on the fate of others
            end = torch.empty((len(which), ends), dtype=torch.long, device=dev)
            for j in range(ends):                           # up or down in each of the four, at evenly spaced thresholds
                up = torch.remainder(number[:, :4] + j * torch.tensor([1, 3, 5, 7], device=dev) / ends, 1.)
                near = torch.minimum(torch.floor(q.clamp(0, 1) * (size - 1) + up).long(), size - 1)
                end[:, j] = place(row[patch] * car.NB + bins, near[:, 0] * So + near[:, 1], near[:, 2] * Ao + near[:, 3], So * So, Ao * Ao)
            keep = flux.amax(1) > 0
            if least:
                chance = (flux.mean(1) / least).clamp_max(1.)
                keep &= number[:, 4] < chance
                flux = flux / chance.clamp_min(1e-300)[:, None]
            starts.append(place(cell, node // (A * A), node % (A * A), S * S, A * A)[which[keep]])
            exits.append(end[keep])
            shares.append(flux[keep].float())
        start, end, share = torch.cat(starts), torch.cat(exits), torch.cat(shares) * (nodes / n / ends)
        del starts, exits, shares
        if bool((share[:, :1] - share).abs().max() <= 1e-6 * share.max()):          # the same in all channels
            share = share[:, :1]
        end, order = torch.sort(end.reshape(-1), stable=True)
        path = torch.div(order, ends, rounding_mode="floor")
        ended, count = torch.unique_consecutive(end, return_counts=True)                # the outgoing nodes that have entries
        self.row, self.first = ended.int(), torch.cat((count.new_zeros(1), torch.cumsum(count, 0))).int()
        self.column, self.share = start[path].int(), share[path].contiguous()           # share [entries, 1 or 3]: of all channels, or one each

    @property
    def entries(self):
        return len(self.column)

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in (self.row, self.first, self.column, self.share))

    @torch.no_grad()
    def by_flux(self, incident=INCIDENT, outgoing=OUTGOING, chunk=1 << 22):
        """The map for who holds the flux at the spatial nodes alone, [1 or 3 colours, outgoing nodes, incident nodes] over the nodes of all the patches: what comes out at a node of light that arrives at one evenly from all
        directions. Of a matrix whose nodes are those of the functional states."""
        from .lobes import node_shares
        car, P, dev = self.car, len(self.patches), self.row.device
        (S, A), (So, Ao) = incident, outgoing
        share = node_shares(car.nz, car.nphi, A, dev).view(car.nz, A * A)
        out = torch.zeros((self.share.shape[1], P * So * So * P * S * S), dtype=DT, device=dev)
        count = (self.first[1:] - self.first[:-1]).long()
        for a in range(0, len(self.row), chunk):
            of, k0, k1 = count[a:a + chunk], int(self.first[a]), int(self.first[min(a + chunk, len(self.row))])
            row, column = torch.repeat_interleave(self.row[a:a + chunk].long(), of), self.column[k0:k1].long()
            cell, spot, angle = torch.div(column, S * S * A * A, rounding_mode="floor"), torch.div(column, A * A, rounding_mode="floor") % (S * S), column % (A * A)
            to = torch.div(row, So * So * Ao * Ao * car.NB, rounding_mode="floor") * So * So + torch.div(row, Ao * Ao, rounding_mode="floor") % (So * So)
            at = to * (P * S * S) + torch.div(cell, car.NB, rounding_mode="floor") * S * S + spot
            weight = share[torch.div(cell % car.NB, car.nphi, rounding_mode="floor"), angle]
            for c in range(len(out)):
                out[c].index_add_(0, at, self.share[k0:k1, c].to(DT) * weight)
        return out.view(len(out), P * So * So, P * S * S).float()

    @torch.no_grad()
    def add(self, x, y):
        """y += the map of x, on the nodes of the patches in their order: x [incident nodes, 3], y [outgoing nodes, 3], single precision."""
        self.run.gather(len(self.row), self.row, self.first, self.column, self.share, self.share.shape[1], x, y)
        return y

    @torch.no_grad()
    def __call__(self, incident, out):
        """out += the map of incident, on the patches' rows of two states."""
        x, (y, own) = patch_rows(incident, self.patches)[0].reshape(-1, 3).float(), patch_rows(out, self.patches)
        whole = own and y.dtype == torch.float32                                    # the state's own memory: add to it in place
        to = self.add(x, y.view(-1, 3) if whole else torch.zeros((y.numel() // 3, 3), device=y.device))
        if not whole:
            view, rows, _ = out.rows(self.patches)
            view[rows] += to.view(len(rows), *view.shape[1:]).to(view.dtype)
        return out
