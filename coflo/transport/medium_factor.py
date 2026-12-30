"""The scattered response of a homogeneous medium, made once in the medium's own coordinates.

A medium answers the incident state on its boundary with an outgoing state on the same boundary. Both are given on the
boundary's patches, in coordinates that move with the object, so the response holds no pose and no other object: like the
operators of the surfaces it belongs to the asset, and a rigid edit reuses it as it is. The sampled operator
(coflo.transport.medium.AtomMediumOperator) evaluates it for every state again: a million atoms drawn from the state, each
through the networks. Here the same learned kernel is evaluated once and kept, in a form that uses what is known about the
transport inside: after a collision light has forgotten where and in which direction it entered, and what leaves the
medium depends only on where the last collision was. So the response is

    state -> first collisions in the medium -> last collisions -> state

The two outer steps are geometry. Along a ray that enters the medium the first collisions are distributed as
exp(-sigma t), and the radiance that leaves along a ray is the integral of the last collisions times exp(-sigma t). The
collisions are kept on a lattice in the medium with about a mean free path between nodes. What is learned is the matrix
between the nodes of the lattice, one per colour channel, fitted by least squares to the kernel (AtomScatterKernel): to the
flux of every exit address per spatial and per angular node, for atoms all over the boundary. The radiance that leaves is continuous
across the borders of the patches, and nothing is drawn at random when a state is applied.

What the outer steps make of the light, a medium does not see in full either. Where in the medium light collides first says little about the direction it came from,
so at a node of the boundary some tens of numbers, the largest singular directions of the whole response in the L2 norm of radiance, say all of the incident
light that the medium tells apart; as many say the directions of what it sends. And of all the light on a patch the medium tells some hundred parts apart. So
the outer steps are kept as products of small matrices, from numbers to numbers:

    numbers at the nodes of a patch -> its parts -> first collisions -> last collisions -> parts -> numbers

A split state holds these numbers on the boundary of a medium in place of its direction nodes (coflo.transport.split_states), as it does on a glossy patch
(coflo.transport.lobes). ``directions`` and ``parts`` say what may be left out.

Light that crosses the medium without a collision keeps its direction. It is a part of the state for itself: direction nodes (lobes.Nodes), and a matrix of paths
between them (coflo.transport.state_matrix). Its lattices have wider intervals than those of the functional states. The paths are drawn, and their noise is what
the choice of lattice adds to: with a third of the paths the wider hats err as much as the states' own ones (WL148C).

The form holds for isotropic scattering (a medium that prefers directions would need the direction at the collisions as
well) and for a kernel in product form. ``ScatterFactor.left`` is what the fit leaves of the kernel, atom by atom.

CompiledMedium puts the factor behind the interface of the sampled operator; the composition (coflo.transport.compose)
takes it as it is, on functional states as on split ones.
"""

import math

import torch

from ..physical.interop import index_torch, to_dr3, to_torch3
from ..physical.tracing import EPS
from .lobes import Columns, Nodes, node_shares
from .medium import atom_features
from .state_matrix import StateMatrix, patch_rows

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)            # (spatial, angular) nodes of the functional states a medium works on


def _hats(t, size):
    """[n, size] hat functions of a lattice of ``size`` nodes on [0, 1] at the points t."""
    return (1 - (t[:, None] * (size - 1) - torch.arange(size, device=t.device)).abs()).clamp_min(0)


def _hat_points(size, device, each=6):
    """Quadrature of the hats of a lattice of ``size`` nodes: points [m] and weights [size, m], every row summing to 1."""
    t = (torch.arange(each * (size - 1), device=device, dtype=DT) + .5) / (each * (size - 1))
    w = _hats(t, size).T
    return t, w / w.sum(1, keepdim=True)


def _pairs(n):
    """Index pairs of an n x n lattice in the order of its nodes."""
    i = torch.arange(n * n)
    return i // n, i % n


def _spots(size, device):
    """[size^2, 4, 2]: four points inside the hat of every node of a spatial lattice, with the mean and the variance of the
    flux of the node. Where a patch is wide (around the pole of a sphere) one node stands for more than a mean free path."""
    t, w = _hat_points(size, device, 24)
    mean = w @ t
    spread = (w @ t ** 2 - mean ** 2).sqrt()
    at = torch.stack([mean - spread, mean + spread], 1)                             # [size, 2]
    i, j = _pairs(size)
    return torch.stack([torch.stack([at[i, a], at[j, b]], -1) for a in range(2) for b in range(2)], 1)


class CollisionLattice:
    """Hat functions on a regular lattice in the asset's frame, for collisions along the rays of boundary atoms."""

    EDGES = (0., .3, .75, 1.35, 2.1, 3., 4.1, 5.5, 7.5)         # of the pieces of a ray, in mean free paths; the last one is open

    def __init__(self, low, high, spacing, sigma):
        self.low, self.sigma = low, sigma
        self.size = torch.ceil((high - low) / spacing).long().clamp_min(1) + 1
        self.step = (high - low) / (self.size - 1)
        self.row, self.count = None, 0
        self.edges = torch.tensor(self.EDGES + (float("inf"),), dtype=DT, device=low.device)

    def along(self, point, travel, length):
        """Rays from ``point`` (asset frame) that travel ``length`` in the medium -> the lattice nodes of their first
        collisions [n, 8 pieces] and the share of the flux that collides there [n, 8 pieces, channels of sigma]. Every
        piece of a ray puts what collides in it at the mean position of these collisions; the far pieces hold little
        flux, but most of what reaches the other side of the medium."""
        mean = float(self.sigma.mean())
        ends = torch.minimum(self.edges / mean, length[:, None])
        a, d = ends[:, :-1], (ends[:, 1:] - ends[:, :-1]).clamp_min(1e-12)
        w = torch.exp(-self.sigma * a[..., None]) * -torch.expm1(-self.sigma * d[..., None])                          # [n, pieces, C]
        t = a + 1 / mean - d / torch.expm1((mean * d).clamp(max=700.))
        x = (point[:, None] + t[..., None] * travel[:, None] - self.low) / self.step
        x = torch.minimum(x.clamp_min(0), (self.size - 1).to(DT) * (1 - 1e-12))
        lower = x.long()
        f = x - lower
        nodes, weights = [], []
        for c in range(8):
            o = torch.tensor([c >> 2 & 1, c >> 1 & 1, c & 1], device=x.device)
            n = lower + o
            nodes.append((n[..., 0] * self.size[1] + n[..., 1]) * self.size[2] + n[..., 2])
            weights.append(torch.where(o.bool(), f, 1 - f).prod(-1, keepdim=True) * w)
        return torch.stack(nodes, 1).flatten(1), torch.stack(weights, 1).flatten(1, 2)

    def table(self, rays, rows, each=1, chunk=1 << 16):
        """Mean of ``along`` over the ``each`` rays of every row. rays(row [n]) -> point, travel, length of the n each
        rays, those of a row together. Returns (row, node of the whole lattice, weight [.., C]) in this order."""
        total, keys, values = int(self.size.prod()), [], []
        for r0 in range(0, rows, chunk):
            row = torch.arange(r0, min(r0 + chunk, rows), device=self.low.device)
            nodes, weights = self.along(*rays(row))
            on = weights.amax(-1) > 1e-7
            key, at = torch.unique((row.repeat_interleave(each)[:, None] * total + nodes)[on], return_inverse=True)
            keys.append(key)
            values.append(torch.zeros(len(key), weights.shape[-1], device=key.device).index_add_(0, at, weights[on].float() / each))
        key = torch.cat(keys)
        return key // total, key % total, torch.cat(values)

    def use(self, *tables):
        """Numbers the nodes that these tables use."""
        used = torch.unique(torch.cat([torch.unique(t[1]) for t in tables]))
        self.row = torch.full((int(self.size.prod()),), -1, dtype=torch.long, device=used.device)
        self.row[used] = torch.arange(len(used), device=used.device)
        self.count = len(used)

    def dense(self, table, first, rows, channel):
        """Rows first .. first + rows of a table as a full matrix over the nodes in use."""
        a, b = torch.searchsorted(table[0], torch.tensor([first, first + rows], device=table[0].device)).tolist()
        out = torch.zeros(rows, self.count, device=table[0].device)
        out[table[0][a:b] - first, self.row[table[1][a:b]]] = table[2][a:b, channel]
        return out


class DirectionLattice:
    """Directions over the hemisphere of the surface frame, the same at every point: ``rings`` elevations, about evenly
    spaced in angle, x ``turns`` azimuths; linear in the cosine and the azimuth between them."""

    def __init__(self, carrier, rings, turns):
        dev = carrier.device
        self.car, self.rings, self.turns, self.count = carrier, rings, turns, rings * turns
        self.z = torch.sin(torch.pi / 2 * (torch.arange(rings, device=dev, dtype=DT) / (rings - 1)) ** 1.25)
        self.z[-1] = 1.

    def coordinates(self):
        """(bin, [zz, pp]) of the directions in the coordinates of the carrier's direction bins."""
        car = self.car
        z = self.z.repeat_interleave(self.turns).clamp(1e-4, 1 - 1e-9)
        turn = (torch.arange(self.turns, device=z.device, dtype=DT) / self.turns).repeat(self.rings) * car.nphi
        ring, sector = (z * car.nz).long().clamp_max(car.nz - 1), (turn + 1e-9).long().clamp_max(car.nphi - 1)
        z0, z1 = ring / car.nz, (ring + 1) / car.nz
        return ring * car.nphi + sector, torch.stack([(z * z - z0 * z0) / (z1 * z1 - z0 * z0), (turn - sector).clamp(0, 1)], -1)

    def weights(self, nodes):
        """[NB nodes^2, count]: every angular node of a state, as the mean over its hat, from the directions here."""
        car, dev = self.car, self.z.device
        t, w = _hat_points(nodes, dev)
        out = []
        for b in range(car.NB):
            ring, sector = b // car.nphi, b % car.nphi
            z0, z1 = ring / car.nz, (ring + 1) / car.nz
            z = torch.sqrt(z0 * z0 + t * (z1 * z1 - z0 * z0))
            i = (torch.searchsorted(self.z, z, right=True) - 1).clamp(0, self.rings - 2)
            f = ((z - self.z[i]) / (self.z[i + 1] - self.z[i])).clamp(0, 1)
            up = torch.zeros(len(t), self.rings, dtype=DT, device=dev)
            up.scatter_add_(1, i[:, None], (1 - f)[:, None]).scatter_add_(1, i[:, None] + 1, f[:, None])
            y = (sector + t) / car.nphi * self.turns
            l = y.long()
            about = torch.zeros(len(t), self.turns, dtype=DT, device=dev)
            about.scatter_add_(1, (l % self.turns)[:, None], (1 - y + l)[:, None]).scatter_add_(1, ((l + 1) % self.turns)[:, None], (y - l)[:, None])
            out.append(torch.einsum("ir,jt->ijrt", w @ up, w @ about).reshape(nodes * nodes, -1))
        return torch.cat(out)


class TooThick(ValueError):
    pass


def _root(x):
    """The square root of a symmetric matrix without negative eigenvalues."""
    size, V = torch.linalg.eigh(x)
    return (V * size.clamp_min(0).sqrt()) @ V.T


def _parts(A, least, block=96, rounds=2):
    """[P, n, R]: for each of the matrices A [P, m, n] its orthonormal right singular directions, those with values above ``least`` first, R the largest number of
    these. By subspace iteration on ``block`` directions, or more where all of them are above."""
    gen, top = torch.Generator(device=A.device).manual_seed(1), min(A.shape[1:])

    def level(x):                                                                   # orthonormal columns; those without a value of their own come out small
        for _ in range(2):
            x = x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-30)
            G = x.mT.double() @ x.double()
            G.diagonal(dim1=1, dim2=2).add_(1e-11 * G.shape[1])
            x = torch.linalg.solve_triangular(torch.linalg.cholesky(G), x.mT.double(), upper=False).mT.float()
        return x
    while True:
        k = min(block, top)
        x = level(torch.randn((len(A), A.shape[2], k), device=A.device, generator=gen))
        for _ in range(rounds):
            x = level(A.mT @ level(A @ x))
        y = A @ x
        size, V = torch.linalg.eigh((y.mT.double() @ y.double()).cpu())              # (many small ones: faster on the host)
        many = max(1, int((size.clamp_min(0).sqrt() > least).sum(1).max()))
        if many < k or k == top:
            return x @ V.flip(2)[:, :, :many].float().to(A.device)
        block *= 2


def _by_frequency(D, spread, m_out, nz, nphi, least):
    """The directions of light that leaves, for lobes.Columns. D [NB A^2, K]: orthonormal in the L2 norm of radiance; m_out [nz A^2]: the measures of the nodes of a sector
    (node_shares); spread [K, K]: the root of the covariance of the light's coefficients in the directions D. The covariance is taken as the mean over all turns by whole
    azimuth sectors, so a direction belongs to one azimuth frequency. Kept are those with a deviation above ``least`` of the largest. -> (what the columns send into the
    sector at azimuth 0 [1, nz A^2, R], the frequency of every column, its partner, [R, K]: the numbers of the columns from the coefficients)."""
    nodes = len(D) // (nz * nphi)
    waves = torch.fft.fft(D.view(nz, nphi, nodes, -1).transpose(1, 2).reshape(nz * nodes, nphi, -1).to(torch.complex128), dim=1)       # [nz A^2, frequency, K]
    found = []
    for m in range(nphi // 2 + 1):
        wave = waves[:, m] if 0 < 2 * m < nphi else waves[:, m].real                 # (no phase at the frequencies that have no partner)
        found.append((wave, wave @ spread.to(wave.dtype)))
        found[-1] += torch.linalg.eigh(found[-1][1].mH @ found[-1][1])
    top, sent, tell, frequency, partner = max(float(size[-1]) for _, _, size, _ in found), [], [], [], []
    for m, (wave, seen, size, V) in enumerate(found):
        keep, pair = (size > least ** 2 * top).nonzero()[:, 0].flip(0), 0 < 2 * m < nphi
        if not len(keep):
            continue
        U, scale = seen @ V[:, keep] / size[keep].sqrt(), math.sqrt((1 + pair) / nphi)
        u, t = U * m_out.sqrt()[:, None] * scale, (U.mH @ wave) * scale
        sent.append(torch.stack((u.real, -u.imag), -1).flatten(1) if pair else u)
        tell.append(torch.stack((t.real, t.imag), 1).flatten(0, 1) if pair else t)
        frequency += [m] * sent[-1].shape[1]
        partner += [1, -1] * len(keep) if pair else [0] * len(keep)
    return torch.cat(sent, 1)[None], frequency, partner, torch.cat(tell)


class Scattered(Columns):
    """The light that a medium scatters, as a part of a split state: at a node of the boundary the numbers of the incident light that the medium tells apart (E),
    and those that say the directions of the light it sends. From the ones to the others leads the ScatterFactor."""

    def __init__(self, nz, nphi, arriving, sent, frequency, partner, m_out):
        self._set(nz, nphi, arriving, sent, frequency, partner, m_out)

    def flux(self):
        """[numbers going out]: the flux that a unit of each sends, over all directions."""
        return self._whole(self._sent).sum((0, 1))

    def dense(self):
        raise TypeError("the light that leaves a medium at a point is not that which arrives there")


class ScatterFactor:
    """The scattered response of a medium asset (see the module text)."""

    @torch.no_grad()
    def __init__(self, operator, lengths, *, spacing=1., cells=24, inward=(12, 24), outward=(9, 16), per_address=4,
                 ridge=1e-5, seed=1, directions=.005, parts=.001):
        """operator: an AtomMediumOperator with a product-form kernel; lengths(point, travel) -> path of world rays through
        the medium. spacing: of the lattice, in mean free paths; cells: the most cells along the asset's longest side
        (beyond it the medium is too thick for this form and an error is raised). inward, outward: elevations and azimuths of the rays at every spatial node. per_address: atoms per boundary
        address the matrix is fitted on. directions: the numbers of a node leave out what changes less than this share of what the first of them does; parts: those of a patch
        what is below this share of the whole response (its largest singular value)."""
        car, kernel, table = operator.car, operator.kernel, operator.table
        dev, NB, P = car.device, car.NB, len(operator.patches)
        self.patches, self.NB = operator.patches, NB
        M = torch.as_tensor(operator.to_object, dtype=DT, device=dev)
        scale = float(torch.linalg.det(M[:3, :3]).abs()) ** (1 / 3)                 # asset units per world unit
        sigma = torch.as_tensor(operator.sigma, dtype=DT, device=dev).reshape(-1) / scale

        def ray(patch, bins, q):
            """World ray of boundary coordinates, and as a ray of the asset with its path through the medium."""
            point, normal, away = car.rays(self.patches[patch], bins, q)
            return (point, normal, away), (point @ M[:3, :3].T + M[:3, 3], torch.nn.functional.normalize(-away @ M[:3, :3].T, dim=-1), lengths(point, -away) * scale)

        # ---- the rays of the boundary: around every spatial node, in all directions of the lattice
        lattices = DirectionLattice(car, *inward), DirectionLattice(car, *outward)

        def boundary(size, lattice):
            spots, (bins, turn) = _spots(size, dev), lattice.coordinates()
            D, n = lattice.count, size * size

            def rays(row):
                d, s = row % D, row // D % n
                q = torch.cat([spots[s], turn[d, None].expand(-1, 4, -1)], -1).view(-1, 4)
                return ray((row // (D * n)).repeat_interleave(4), bins[d].repeat_interleave(4), q)[1]
            return rays, P * n * D
        q = torch.quasirandom.SobolEngine(4, scramble=True, seed=int(seed)).draw(P * NB * per_address, dtype=DT).to(dev)
        address = torch.arange(P * NB, device=dev).repeat_interleave(per_address)
        world, atoms = ray(address // NB, address % NB, q)                          # what the matrix is fitted on
        features = atom_features(*world, operator.to_object)
        n = len(features)
        low, high = atoms[0].amin(0), atoms[0].amax(0)
        margin = .02 * (high - low).max()
        if float((high - low).max() * sigma.mean()) > cells * spacing:
            raise TooThick(f"a medium of {float((high - low).max() * sigma.mean()):.0f} mean free paths needs more than {cells} cells of {spacing}")
        self.lattice = L = CollisionLattice(low - margin, high + margin, spacing / float(sigma.mean()), sigma)
        (enter, rows_in), (leave, rows_out) = [(L.table(rays, rows, 4), rows) for rays, rows in (boundary(INCIDENT[0], lattices[0]), boundary(OUTGOING[0], lattices[1]))]
        atoms = L.table(lambda row: tuple(v[row] for v in atoms), n)
        L.use(enter, leave, atoms)
        C, D = len(sigma), lattices[1].count
        # ---- states to and from the directions of the rays; the measure of the outgoing nodes
        ns, na = OUTGOING[0] ** 2, OUTGOING[1] ** 2
        angle_in = lattices[0].weights(INCIDENT[1])                                 # [NB 49, rays inward]
        volume = lambda n: torch.tensor([.5] + [1.] * (n - 2) + [.5], dtype=DT, device=dev) / (n - 1)
        i, j = _pairs(OUTGOING[1])
        measure = (volume(OUTGOING[1])[i] * volume(OUTGOING[1])[j]).repeat(NB) * car.bin_projected.to(DT).repeat_interleave(na)
        angle_out = (lattices[1].weights(OUTGOING[1]) * measure[:, None]).float()   # [NB 121, D]
        i, j = _pairs(OUTGOING[0])
        mass = getattr(car, "node_mass", lambda size: None)(OUTGOING[0])            # of the u hats, in a chart that is not uniform
        mass = volume(OUTGOING[0]).expand(P, -1) if mass is None else mass[self.patches].to(DT)
        area = (car.patch_area[self.patches].to(DT)[:, None] * mass[:, i] * volume(OUTGOING[0])[j]).float()          # [P, 25]
        # ---- least squares: leave . matrix . enter = kernel
        V = [L.dense(atoms, 0, n, c) for c in range(C)]
        logp = torch.cat([kernel.patch_logp(f, table).exp() * kernel.albedo(f)[:, None] for f in features.split(16384)])     # [n, P, 3]
        by_bin = angle_out.view(NB, na, D).sum(1)                                   # [NB, D]
        # every marginal node counts by the square of its flux over that of an even distribution
        ws, wa = float(OUTGOING[0]), float(OUTGOING[1])
        gram = torch.zeros(C, L.count, L.count, dtype=DT, device=dev)
        cross = torch.zeros(3, n, L.count, device=dev)
        size, chunk = torch.zeros((), dtype=DT, device=dev), 4096
        for j in range(P):
            leaves = []                                                             # the marginal nodes of this patch from the last collisions
            for c in range(C):
                d = L.dense(leave, j * ns * D, ns * D, c)
                used = torch.nonzero(d.sum(0) > 0)[:, 0]
                d = d[:, used].view(ns, D, -1) * area[j][:, None, None]
                xs = torch.einsum("bd,sdy->bsy", by_bin, d).flatten(0, 1) * ws
                xa = (angle_out @ d.sum(0)) * wa
                gram[c][used[:, None], used] += (xs.T @ xs + xa.T @ xa).double()
                leaves.append((used, xs, xa))
            for a in range(0, n, chunk):
                f = kernel.pair_features(features[a:a + chunk], table[j][None].expand(len(features[a:a + chunk]), 12))
                m = len(f)
                with torch.autocast("cuda", dtype=torch.float16, enabled=operator.half):
                    pb = kernel.bin_logp(f)
                    ls, la = kernel.node_logp(f[:, None].expand(m, NB, 16).reshape(-1, 16), operator.bin_dir[None].expand(m, NB, 3).reshape(-1, 3))
                w = (pb.float().exp() * logp[a:a + m, j, :, None]).permute(1, 0, 2)[..., None]                       # [3, m, NB, 1]
                S = (ls.float().exp().view(m, NB, 3, ns).permute(2, 0, 1, 3) * w * ws).flatten(2)
                A = (la.float().exp().view(m, NB, 3, na).permute(2, 0, 1, 3) * w * wa).flatten(2)
                size += S.pow(2).sum(dtype=DT) + A.pow(2).sum(dtype=DT)
                for k in range(3):
                    used, xs, xa = leaves[k % C]
                    cross[k][a:a + m, used] += S[k] @ xs + A[k] @ xa
        size = float(size)
        def factor(G):
            G.diagonal().add_(ridge * float(G.diagonal().max()))                    # nodes that few rays reach stay small
            return torch.linalg.cholesky(G)
        out = [factor(gram[c].clone()) for c in range(C)]
        in_ = [factor((v.T @ v).double()) for v in V]
        matrix, left = [], size
        for k in range(3):
            c = k % C
            m = torch.cholesky_solve(torch.cholesky_solve((cross[k].T @ V[c]).double(), out[c]).T, in_[c]).T        # [last, first]
            half = V[c] @ m.T.float()                                               # [n, last]
            left += float((half * (half @ gram[c].float())).sum(dtype=DT) - 2 * (half * cross[k]).sum(dtype=DT))
            matrix.append(m.float())
        self.left = (max(left, 0.) / size) ** .5                                    # atom by atom, over all exit nodes
        self.matrix = torch.stack(matrix)                                           # [3, nodes, nodes]
        self._to_numbers(car, enter, leave, angle_in, angle_out.to(DT), area.to(DT), float(directions), float(parts))
        # what the lattices lose or add on the way, taken back for an even illumination of the whole boundary
        even = (car.patch_area[self.patches].to(DT)[:, None] * car.bin_projected.to(DT)).float()             # [P, NB]
        v = volume(INCIDENT[0]), volume(INCIDENT[1])
        nodes = (torch.outer(v[1], v[1]).reshape(-1, 1) * torch.outer(v[0], v[0]).reshape(1, -1)).float()
        arriving = self.form.encode((even[:, :, None, None] * nodes).flatten(1, 2)[..., None].expand(-1, -1, -1, 3))
        out = torch.einsum("pksc,k->c", self.apply(arriving, torch.zeros((P, self.form.leaving, ns, 3), device=dev)).to(DT), self.form.flux())
        true = torch.einsum("a,ac->c", even.view(-1)[address].to(DT) / per_address, logp.sum(1, dtype=DT))
        self.matrix *= (true / out).float()[:, None, None]

    def _to_numbers(self, car, enter, leave, angle_in, angle_out, area, directions, parts):
        """The numbers of a node, coming in and going out (``form``, a Scattered), and both outer steps as products between them and the lattice:
          gather [P, parts, numbers x 49], first [N, P x parts], last [P x parts, N], spread [P, numbers x 25, parts], one of each for a channel of sigma.
        All in the L2 norm of radiance, where a node counts by its area and its projected solid angle. That says which numbers matter; what is applied are the tables of the rays."""
        L, P, N, dev = self.lattice, len(self.patches), self.lattice.count, area.device
        inner, outer = INCIDENT[0] ** 2, OUTGOING[0] ** 2
        everywhere = lambda m: m.view(car.nz, 1, -1).expand(-1, car.nphi, -1).reshape(-1)               # from the nodes of a sector to those of all
        m_in, m_out = everywhere(node_shares(car.nz, car.nphi, INCIDENT[1], dev)), node_shares(car.nz, car.nphi, OUTGOING[1], dev)
        axis = torch.tensor([.5] + [1.] * (INCIDENT[0] - 2) + [.5], dtype=DT, device=dev) / (INCIDENT[0] - 1)
        spot = car.patch_area[self.patches].to(DT)[:, None] * torch.outer(axis, axis).reshape(1, -1)                    # [P, 49]
        (Qi, Ri), (Qo, Ro) = torch.linalg.qr(angle_in * m_in.sqrt()[:, None]), torch.linalg.qr(angle_out / everywhere(m_out).sqrt()[:, None])

        def block(table, R, nodes, weight, p, c):                                   # [spatial nodes, orthonormal directions, N] of a patch
            rows = nodes * R.shape[1]
            return torch.einsum("kd,sdn->skn", R.float(), L.dense(table, p * rows, rows, c).view(nodes, -1, N)) * weight[p].float().sqrt()[:, None, None]
        coming = lambda p, c: block(enter, Ri, inner, spot, p, c)
        going = lambda p, c: block(leave, Ro, outer, area, p, c)
        gram = lambda of, c: sum((x.T @ x).to(DT) for x in (of(p, c).reshape(-1, N) for p in range(P)))
        M, C = self.matrix.to(DT), enter[2].shape[1]
        ahead, behind, whole = [], [], 0.                       # per channel the roots of: what the first collisions cause outside, what white light makes of the last ones
        for c in range(C):
            of = M[c::C]                                        # (the colours that share this channel)
            H, Z = gram(going, c), gram(coming, c)
            ahead.append(_root((of.mT @ H @ of).mean(0)))
            behind.append(_root((of @ Z @ of.mT).mean(0)))
            whole = max(whole, float(torch.linalg.eigvalsh(ahead[-1] @ Z @ ahead[-1])[-1].sqrt()))
        spread = lambda of, by: sum(torch.einsum("skn,sln->kl", x, x).to(DT) for x in (of(p, c) @ by[c].float() for c in range(C) for p in range(P)))
        size, V = torch.linalg.eigh(spread(coming, ahead))
        V = V[:, size > directions ** 2 * size[-1]].flip(1)
        sent, frequency, partner, tell = _by_frequency(Qo, _root(spread(going, behind)), m_out, car.nz, car.nphi, directions)
        self.form = Scattered(car.nz, car.nphi, (Qi @ V) / m_in.sqrt()[:, None], sent, frequency, partner, m_out)
        K, T = self.form.numbers, self.form.leaving
        some = max(1, (1 << 28) // (N * max(inner * K, outer * T)))                 # patches at a time
        ga, fi, la, sp = ([[] for _ in range(C)] for _ in range(4))
        for c in range(C):
            for ps in torch.arange(P).split(some):
                A = torch.stack([torch.einsum("kl,skn->nsl", V.float(), coming(p, c)).reshape(N, -1) for p in ps.tolist()])                # [.., N, 49 K]
                v = _parts(ahead[c].float() @ A, parts * whole)
                fi[c].append(A @ v)
                ga[c].append(v.view(len(ps), inner, K, -1) / spot[ps].float().sqrt()[:, :, None, None])
                A = torch.stack([torch.einsum("lk,skn->nsl", tell.float(), going(p, c)).reshape(N, -1) for p in ps.tolist()])               # [.., N, 25 T]
                u = _parts(behind[c].float() @ A, parts * whole)
                la[c].append(A @ u)
                sp[c].append(u.view(len(ps), outer, T, -1) * area[ps].float().sqrt()[:, :, None, None])

        def together(v, order):                                                     # as many parts for every patch and channel
            most = max(x.shape[-1] for of in v for x in of)
            return [order(torch.cat([torch.nn.functional.pad(x, (0, most - x.shape[-1])) for x in of])).contiguous() for of in v]
        self.gather = together(ga, lambda x: x.permute(0, 3, 2, 1).flatten(2))
        self.first = together(fi, lambda x: x.permute(1, 0, 2).flatten(1))
        self.last = together(la, lambda x: x.permute(0, 2, 1).flatten(0, 1))
        self.spread = together(sp, lambda x: x.permute(0, 2, 1, 3).flatten(1, 2))

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in (self.matrix, self.form.E, *self.gather, *self.first, *self.last, *self.spread))

    @staticmethod
    def _each(tables, x):
        """The tables on [.., n, 3] values: one table for all channels, or one for each"""
        return tables[0] @ x if len(tables) == 1 else torch.cat([d @ x[..., c:c + 1] for c, d in enumerate(tables)], -1)

    def apply(self, arriving, leaving):
        """leaving [P, numbers going out, 25, 3] += the scattered response to arriving [P, numbers coming in, 49, 3]."""
        P = len(self.patches)
        z = self._each(self.first, self._each(self.gather, arriving.reshape(P, -1, 3)).reshape(-1, 3))
        z = torch.bmm(self.matrix, z.T[..., None])[..., 0].T
        z = self._each(self.last, z).view(P, -1, 3)
        to = leaving.view(P, -1, 3)
        if len(self.spread) == 1:
            to.baddbmm_(self.spread[0], z)
        else:
            to += self._each(self.spread, z)
        return leaving


def across(medium, adapter, point, travel):
    """(where world rays from the medium's boundary through it meet the boundary again, the way there: 0 where they do not)."""
    import mitsuba as mi
    step = (getattr(adapter, "medium", None) or {}).get("offset", EPS)
    si = adapter.scene.ray_intersect(mi.Ray3f(to_dr3(point + travel * step, mi.Point3f), to_dr3(travel)))
    hit = si.is_valid().torch().bool() & (index_torch(adapter.shape_index(si)) == medium.spec)
    length = si.t.torch().to(DT) + step
    return si, torch.where(hit, length, torch.zeros_like(length))


def compiled_medium(operator, adapter, **options):
    """A medium asset's operator with its scattered response made once (CompiledMedium; of a node kernel medium_nodes.CompiledNodes), or the operator itself where the
    form does not hold: a kernel that is not in product form, a medium too thick for the lattice."""
    if type(operator).__name__ == "NodeMediumOperator":
        from .medium_nodes import CompiledNodes
        return CompiledNodes(operator, adapter, **options)
    if not getattr(operator, "address_product", False):
        return operator
    try:
        return CompiledMedium(operator, adapter, **options)
    except TooThick:
        return operator


class CompiledMedium:
    """M = M_scat + M_ball of a medium asset: M_scat from its factor, M_ball as a matrix of its paths
    (coflo.transport.state_matrix). Takes the place of an AtomMediumOperator in a composition on states, in every pose of
    the object. ``forms``: the parts that a split state has on the boundary (coflo.transport.split_states), one for each term.

    The light that crosses without a collision goes straight on from every node of the incident state. Of a medium many mean free
    paths thick most of it arrives with nothing: a path that brings less than ``faint`` of its light across is kept with a
    probability in proportion to that, and then stands for the ones left out."""

    interface = "state"

    on_kernels = True                                           # a response asks nothing of Dr.Jit, whose launches stand in order with torch's default stream alone (FirstHitRenderer.update)

    def __init__(self, operator, adapter, *, faint=.02, paths=2., nodes=(4, 6), seed=1, **options):
        """operator: the AtomMediumOperator of the asset in the pose the adapter's scene has now (the paths through the
        medium are ray queries). paths: for a node of the light that arrives; nodes: the direction nodes along an axis of a bin for the light that crosses, coming in
        and going out (lobes.Nodes). options: of ScatterFactor."""
        self.operator = operator
        car = self.car = operator.car
        self.spec, self.patches = operator.spec, operator.patches
        self.continued, self.response_options = operator.continued, operator.response_options
        self.scatter = ScatterFactor(operator, lambda point, travel: self._across(adapter, point, travel)[1], seed=seed, **options)

        def straight(point, travel, number, gen):
            si, length = self._across(adapter, point, travel)
            on = torch.nonzero(length > 0)[:, 0]
            prim = index_torch(si.prim_index)[on] if self.car.specs[self.spec].kind == "mesh" else None
            patch, bins, q, _ = self.car.address(torch.full_like(on, self.spec), to_torch3(si.p)[on], travel[on], prim)
            flux = torch.exp(-torch.as_tensor(operator.sigma, dtype=DT, device=on.device) * length[on, None])
            return on, (patch, bins, q), flux.expand(-1, 3)
        across = Nodes(car.nz, car.nphi, *nodes, incident=INCIDENT[1], outgoing=OUTGOING[1], device=car.device)
        self.crossing = StateMatrix(car, self.patches, straight, each=paths, ends=1, least=faint, most=1 << 26, seed=seed,
                                    nodes=((INCIDENT[0], across.coming), (OUTGOING[0], across.going)), by_direction=True)
        self.forms = self.scatter.form, across

    def _across(self, adapter, point, travel):
        return across(self, adapter, point, travel)

    def nbytes(self):
        return self.scatter.nbytes() + self.crossing.nbytes()

    @torch.no_grad()
    def respond(self, incident, out, *, terms=("scattered", "ballistic"), **_):
        """out += the response to incident, on two split states that hold this medium's numbers: ``of`` gives them for a form. An outgoing or a read state."""
        scattered, across = self.forms
        if "scattered" in terms:
            self.scatter.apply(incident.of(scattered), out.of(scattered))
        if "ballistic" in terms:
            self.crossing.add(incident.of(across).view(-1, 3), out.of(across).view(-1, 3))
        return out

    @torch.no_grad()
    def __call__(self, incident, out, *, terms=("scattered", "ballistic"), **_):
        """The interface of AtomMediumOperator, on functional states (whose packets, seed and exits per atom have no part here)."""
        P, NB, (S, A), (So, Ao) = len(self.patches), self.car.NB, INCIDENT, OUTGOING
        x, (y, own) = patch_rows(incident, self.patches)[0].float(), patch_rows(out, self.patches)
        light = x.reshape(P, NB, S * S, A * A, 3).transpose(2, 3).reshape(P, NB * A * A, S * S, 3)
        whole = own and y.dtype == torch.float32                                    # the state's own memory: add to it in place
        to = (y if whole else torch.zeros(y.shape, device=y.device)).view(P, NB, So * So, Ao * Ao, 3)
        for form, term, respond in zip(self.forms, ("scattered", "ballistic"), (self.scatter.apply, lambda a, b: self.crossing.add(a.reshape(-1, 3), b.view(-1, 3)))):
            if term in terms:
                z = torch.zeros((P, form.leaving, So * So, 3), device=y.device)
                respond(form.encode(light), z)
                form.table(z, to, add=True)
        if not whole:
            view, rows, _ = out.rows(self.patches)
            view[rows] += to.view(y.shape).to(view.dtype)
        return out
