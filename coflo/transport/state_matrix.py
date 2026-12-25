"""A map from the incident to the outgoing state of an object, drawn once and kept as a sparse matrix.

For light that comes out of an object ray by ray: it enters at a point of the boundary in a direction, and comes out again at a
point in a direction. On the boundary's own coordinates, which move with the object, this map is always the same, so the paths
that a sampled operator draws anew for every state are followed once here, and what became of them is a matrix between the
nodes of the two states:

  a path      starts at a node of the incident lattice (point and direction drawn from the node's hats) and comes out in one
              place, with what it carries there
  its entries ``ends`` of the 16 nodes of the outgoing lattice around that place, drawn in proportion to the hats' weights
  applied     out[end] += share * in[start]: a product with a matrix in compressed rows

The choices are free of bias: the expectation of the matrix is the map. Every node of the incident state has the same
number of paths (or every second, .. node, where a boundary has more nodes than ``most`` entries allow), so no part of the
light is left to chance, only where it comes out. The same entries serve every build, so an edit does not change their noise:
what an edit leaves as it was stays as it was.

Used for dielectric objects (coflo.transport.domain_factor) and for the light that crosses a medium without a collision
(coflo.transport.medium_factor).
"""

import warnings

import torch

from .delta_chains import _lattice

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)            # (spatial, angular) nodes of the states


def patch_rows(field, patches):
    """The rows of these patches in a state, [len(patches), NB, per, 3]: the state's own memory where they lie together
    (then the second value is True), else a copy."""
    view, rows, _ = field.rows(patches)
    first, n = int(rows[0]), len(rows)
    together = bool((rows == torch.arange(first, first + n, device=rows.device)).all())
    return (view[first:first + n] if together else view[rows]), together


def _around(node, size, number):
    """Places in [0, 1] drawn from the hat functions of the nodes [n] of an axis with ``size`` nodes."""
    t = torch.where(number < .5, torch.sqrt(2 * number) - 1, 1 - torch.sqrt((2 * (1 - number)).clamp_min(0)))
    t = torch.where(node == 0, t.abs(), torch.where(node == size - 1, -t.abs(), t))
    return ((node + t) / (size - 1)).clamp(0, 1)


class StateMatrix:
    """A map from the incident to the outgoing state of an object's patches, in drawn entries (see the module text)."""

    @torch.no_grad()
    def __init__(self, car, patches, follow, *, each=2., ends=2, most=1 << 25, least=0., seed=1, chunk=1 << 19):
        """follow(point, travel, number, gen) -> (which [m], (patch, bins, q) [m], flux [m, 3]): of world rays that arrive at the
        boundary with one unit of flux the ones that come out again, where, and what they carry; number: one in [0, 1) for each
        ray, for a choice among its exits. each: paths for a node of the incident state; ends: entries of a path (a power of
        two); most: entries in all. least: a path that carries less goes on with a probability in proportion to what it carries,
        and then carries this much."""
        self.car, self.patches = car, patches
        P, dev = len(patches), car.device
        (S, A), (So, Ao) = INCIDENT, OUTGOING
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
            number = torch.rand(q.shape, dtype=q.dtype, device=dev, generator=gen)
            end = torch.empty((len(which), ends), dtype=torch.long, device=dev)
            for j in range(ends):                           # up or down in each of the four, at evenly spaced thresholds
                up = torch.remainder(number + j * torch.tensor([1, 3, 5, 7], device=dev) / ends, 1.)
                near = torch.minimum(torch.floor(q.clamp(0, 1) * (size - 1) + up).long(), size - 1)
                end[:, j] = ((((row[patch] * car.NB + bins) * So + near[:, 0]) * So + near[:, 1]) * Ao + near[:, 2]) * Ao + near[:, 3]
            keep = flux.amax(1) > 0
            if least:
                chance = (flux.mean(1) / least).clamp_max(1.)
                keep &= torch.rand(len(flux), dtype=flux.dtype, device=dev, generator=gen) < chance
                flux = flux / chance.clamp_min(1e-300)[:, None]
            starts.append(at[which[keep]])
            exits.append(end[keep])
            shares.append(flux[keep].float())
        start, end, share = torch.cat(starts), torch.cat(exits), torch.cat(shares) * (nodes / n / ends)
        del starts, exits, shares
        if bool((share[:, :1] - share).abs().max() <= 1e-6 * share.max()):          # the same in all channels
            share = share[:, :1]
        rows = P * car.NB * So * So * Ao * Ao
        end, order = torch.sort(end.reshape(-1), stable=True)
        path = torch.div(order, ends, rounding_mode="floor")
        first = torch.cat((torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(torch.bincount(end, minlength=rows), 0))).int()
        column = start[path].int()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # torch calls its compressed rows a beta feature
            self.matrix = [torch.sparse_csr_tensor(first, column, share[path, c].contiguous(), size=(rows, nodes))      # of all channels, or one each
                           for c in range(share.shape[1])]

    def nbytes(self):
        shared = (self.matrix[0].crow_indices(), self.matrix[0].col_indices())
        return sum(v.numel() * v.element_size() for v in (*shared, *(m.values() for m in self.matrix)))

    @torch.no_grad()
    def __call__(self, incident, out):
        """out += the map of incident, on the patches' rows of two states."""
        x, (y, own) = patch_rows(incident, self.patches)[0].reshape(-1, 3).float(), patch_rows(out, self.patches)
        whole = own and y.dtype == torch.float32                                    # the state's own memory: add to it in place
        to = y.view(-1, 3) if whole else torch.zeros((y.numel() // 3, 3), device=y.device)
        if len(self.matrix) == 1:
            to.addmm_(self.matrix[0], x)
        else:
            for c, m in enumerate(self.matrix):
                to[:, c] += (m @ x[:, c:c + 1])[:, 0]
        if not whole:
            view, rows, _ = out.rows(self.patches)
            view[rows] += to.view(len(rows), *view.shape[1:]).to(view.dtype)
        return out
