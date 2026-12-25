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
flux of every exit address per spatial and per angular node, for atoms all over the boundary. A state with 2,401 nodes per
address passes through a thousand numbers per channel without losing its directions, the radiance that leaves is continuous
across the borders of the patches, and nothing is drawn at random when a state is applied.

The form holds for isotropic scattering (a medium that prefers directions would need the direction at the collisions as
well) and for a kernel in product form. ``ScatterFactor.left`` is what the fit leaves of the kernel, atom by atom.

CompiledMedium puts the factor behind the interface of the sampled operator; the composition (coflo.transport.compose)
takes it as it is.
"""

import warnings

import torch

from ..physical.interop import index_torch, to_dr3, to_torch3
from ..physical.tracing import EPS
from .medium import atom_features
from .state_matrix import StateMatrix, patch_rows

DT = torch.float64
INCIDENT, OUTGOING = (7, 7), (5, 11)            # (spatial, angular) nodes of the states a medium works on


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

    def compressed(self, table, rows, transposed=False):
        """A table as compressed rows [rows, nodes in use], or transposed, one per channel."""
        at, node, weights = table[0], self.row[table[1]], table[2]
        shape = (rows, self.count)
        if transposed:
            order = torch.argsort(node, stable=True)
            at, node, weights, shape = node[order], at[order], weights[order], shape[::-1]
        start = torch.cat([torch.zeros(1, dtype=torch.long, device=at.device), torch.cumsum(torch.bincount(at, minlength=shape[0]), 0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                                         # torch calls its compressed rows a beta feature
            return [torch.sparse_csr_tensor(start.int(), node.int(), w.contiguous(), size=shape) for w in weights.unbind(1)]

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


class ScatterFactor:
    """The scattered response of a medium asset (see the module text)."""

    @torch.no_grad()
    def __init__(self, operator, lengths, *, spacing=1., cells=24, inward=(12, 24), outward=(9, 16), per_address=4,
                 ridge=1e-5, seed=1):
        """operator: an AtomMediumOperator with a product-form kernel; lengths(point, travel) -> path of world rays through
        the medium. spacing: of the lattice, in mean free paths; cells: the most cells along the asset's longest side
        (beyond it the medium is too thick for this form and an error is raised). inward, outward: elevations and azimuths of the rays at every spatial node. per_address: atoms per boundary
        address the matrix is fitted on."""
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
        self.enter, self.leave = L.compressed(enter, rows_in, transposed=True), L.compressed(leave, rows_out)
        # ---- states to and from the directions of the rays; the measure of the outgoing nodes
        ns, na = OUTGOING[0] ** 2, OUTGOING[1] ** 2
        self.angle_in = lattices[0].weights(INCIDENT[1]).float()                    # [NB 49, rays inward]
        volume = lambda n: torch.tensor([.5] + [1.] * (n - 2) + [.5], dtype=DT, device=dev) / (n - 1)
        i, j = _pairs(OUTGOING[1])
        measure = (volume(OUTGOING[1])[i] * volume(OUTGOING[1])[j]).repeat(NB) * car.bin_projected.to(DT).repeat_interleave(na)
        self.angle_out = (lattices[1].weights(OUTGOING[1]) * measure[:, None]).float()      # [NB 121, D]
        i, j = _pairs(OUTGOING[0])
        mass = getattr(car, "node_mass", lambda size: None)(OUTGOING[0])            # of the u hats, in a chart that is not uniform
        mass = volume(OUTGOING[0]).expand(P, -1) if mass is None else mass[self.patches].to(DT)
        self.area = (car.patch_area[self.patches].to(DT)[:, None] * mass[:, i] * volume(OUTGOING[0])[j]).float()     # [P, 25]
        # ---- least squares: leave . matrix . enter = kernel
        V = [L.dense(atoms, 0, n, c) for c in range(C)]
        logp = torch.cat([kernel.patch_logp(f, table).exp() * kernel.albedo(f)[:, None] for f in features.split(16384)])     # [n, P, 3]
        by_bin = self.angle_out.view(NB, na, D).sum(1)                              # [NB, D]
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
                d = d[:, used].view(ns, D, -1) * self.area[j][:, None, None]
                xs = torch.einsum("bd,sdy->bsy", by_bin, d).flatten(0, 1) * ws
                xa = (self.angle_out @ d.sum(0)) * wa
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
        # what the lattices lose or add on the way, taken back for an even illumination of the whole boundary
        even = (car.patch_area[self.patches].to(DT)[:, None] * car.bin_projected.to(DT)).float()             # [P, NB]
        v = volume(INCIDENT[0]), volume(INCIDENT[1])
        nodes = (torch.outer(v[0], v[0]).reshape(-1, 1) * torch.outer(v[1], v[1]).reshape(1, -1)).float()
        out = (self.radiance((even[:, :, None, None] * nodes)[..., None].expand(-1, -1, -1, -1, 3)) * self.area[:, :, None, None]
               * self.angle_out.sum(0)[:, None]).sum((0, 1, 2), dtype=DT)
        true = torch.einsum("a,ac->c", even.view(-1)[address].to(DT) / per_address, logp.sum(1, dtype=DT))
        self.matrix *= (true / out).float()[:, None, None]

    def nbytes(self):
        t = [self.matrix, self.angle_in, self.angle_out, self.area]
        t += [v for d in self.enter + self.leave for v in (d.crow_indices(), d.col_indices(), d.values())]
        return sum(v.numel() * v.element_size() for v in t)

    @staticmethod
    def _each(tables, x):
        """The tables on [n, 3] values: one table for all channels, or one for each"""
        return tables[0] @ x if len(tables) == 1 else torch.stack([(d @ x[:, c:c + 1])[:, 0] for c, d in enumerate(tables)], -1)

    def radiance(self, incident):
        """The incident rows [P, NB, 2401, 3] -> radiance that leaves at the spatial nodes in the directions of the rays
        [P, 25, D, 3]."""
        P, NB = len(self.patches), self.NB
        x = incident.reshape(P, NB, INCIDENT[0] ** 2, INCIDENT[1] ** 2, 3)
        x = torch.einsum("pbnac,bad->pndc", x, self.angle_in.view(NB, INCIDENT[1] ** 2, -1)).reshape(-1, 3)
        z = torch.bmm(self.matrix, self._each(self.enter, x).T[..., None])[..., 0].T.contiguous()
        return self._each(self.leave, z).view(P, OUTGOING[0] ** 2, -1, 3).clamp_min_(0)

    def apply(self, incident, out):
        """out (rows of the patches [P, NB, 3025, 3]) += the scattered response to the incident rows [P, NB, 2401, 3]."""
        y = self.radiance(incident) * self.area[:, :, None, None]
        y = torch.einsum("psdc,ad->psca", y, self.angle_out)                        # [P, 25, 3, NB 121]
        out.view(len(y), self.NB, OUTGOING[0] ** 2, -1, 3).add_(y.view(len(y), OUTGOING[0] ** 2, 3, self.NB, -1).permute(0, 3, 1, 4, 2))


def compiled_medium(operator, adapter, **options):
    """A medium asset's operator with its scattered response made once (CompiledMedium), or the operator itself where the
    form does not hold: a kernel that is not in product form, a medium too thick for the lattice."""
    if not getattr(operator, "address_product", False):
        return operator
    try:
        return CompiledMedium(operator, adapter, **options)
    except TooThick:
        return operator


class CompiledMedium:
    """M = M_scat + M_ball of a medium asset: M_scat from its factor, M_ball as a matrix of its paths
    (coflo.transport.state_matrix). Takes the place of an AtomMediumOperator in a composition on states, in every pose of
    the object.

    The light that crosses without a collision goes straight on from every node of the incident state. Of a medium many mean free
    paths thick most of it arrives with nothing: a path that brings less than ``faint`` of its light across is kept with a
    probability in proportion to that, and then stands for the ones left out."""

    def __init__(self, operator, adapter, *, faint=.02, seed=1, **options):
        """operator: the AtomMediumOperator of the asset in the pose the adapter's scene has now (the paths through the
        medium are ray queries). options: of ScatterFactor."""
        self.operator = operator
        self.car, self.spec, self.patches = operator.car, operator.spec, operator.patches
        self.continued, self.response_options = operator.continued, operator.response_options
        self.scatter = ScatterFactor(operator, lambda point, travel: self._across(adapter, point, travel)[1], seed=seed, **options)

        def straight(point, travel, number, gen):
            si, length = self._across(adapter, point, travel)
            on = torch.nonzero(length > 0)[:, 0]
            prim = index_torch(si.prim_index)[on] if self.car.specs[self.spec].kind == "mesh" else None
            patch, bins, q, _ = self.car.address(torch.full_like(on, self.spec), to_torch3(si.p)[on], travel[on], prim)
            flux = torch.exp(-torch.as_tensor(operator.sigma, dtype=DT, device=on.device) * length[on, None])
            return on, (patch, bins, q), flux.expand(-1, 3)
        self.crossing = StateMatrix(self.car, self.patches, straight, each=2., ends=1, least=faint, most=1 << 26, seed=seed)

    def _across(self, adapter, point, travel):
        """(where world rays from the medium's boundary through it meet the boundary again, the way there: 0 where they do not)."""
        import mitsuba as mi
        step = (getattr(adapter, "medium", None) or {}).get("offset", EPS)
        si = adapter.scene.ray_intersect(mi.Ray3f(to_dr3(point + travel * step, mi.Point3f), to_dr3(travel)))
        hit = si.is_valid().torch().bool() & (index_torch(adapter.shape_index(si)) == self.spec)
        length = si.t.torch().to(DT) + step
        return si, torch.where(hit, length, torch.zeros_like(length))

    def nbytes(self):
        return self.scatter.nbytes() + self.crossing.nbytes()

    @torch.no_grad()
    def __call__(self, incident, out, *, terms=("scattered", "ballistic"), **_):
        """The interface of AtomMediumOperator (whose packets, seed and exits per atom have no part here)."""
        if "scattered" in terms:
            x, (y, own) = patch_rows(incident, self.patches)[0].float(), patch_rows(out, self.patches)
            if own and y.dtype == torch.float32:
                self.scatter.apply(x, y)
            else:
                part = torch.zeros(y.shape, device=y.device)
                self.scatter.apply(x, part)
                view, rows, _ = out.rows(self.patches)
                view[rows] += part.to(view.dtype)
        if "ballistic" in terms:
            self.crossing(incident, out)
        return out
