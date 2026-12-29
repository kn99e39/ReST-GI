"""Where the light that arrives on a patch comes from, at a chosen resolution (a candidate beside the dense scalar relation of
``coflo.transport.relations``, which it does not replace).

A patch is cut into cells: ``space`` x ``space`` equal parts of its lattice coordinates times ``angle`` x ``angle`` parts of
every direction bin (equal projected solid angle, the coordinates the state lattices use). The relation is the exchange K between
cells, the light flux per unit radiance that travels between them (area times projected solid angle, unoccluded):

  e(a) = sum_b K[a, b] L(b)          e: flux arriving in cell a,  L: mean radiance leaving cell b,  K[a, b] = K[b, a]

K depends on the geometry only: no material, no light, no learned part. It is estimated from rays that leave every patch uniformly
in area with a cosine distribution. A ray from a to b says the same as one from b to a, so both count: with r rays per unit
of exchange (rays of the patch / (its area times pi)) K[a, b] = (n_ab + n_ba) / (r_a + r_b). A patch far smaller than its neighbour is
thus known from its own rays; judged from the neighbour's alone, one lucky ray would hand its light on a hundredfold.

Parts of a patch may never see light: they lie under another surface (a picture on a wall, faces of a model that coincide) or
inside another object. No light arrives there and nobody sees them, so the radiance of a cell is the light it returns divided by
its exposed part, not by its area. A ray is dark if it meets the back of a surface, or if a packet sent back along it from its
far end does not arrive where it started: a ray starts a small step in front of its surface, which may be beyond a cover that
touches it. A place is hidden if all rays from it are dark; ``CellRelation.exposed`` is the share of a cell that is not hidden.

``trace_rays`` draws the rays once for a geometry and keeps their two addresses; ``CellRelation`` sums them to any cell size.
"""

import torch

from ..physical.interop import index_torch, release_device_memory, to_torch3
from ..physical.tracing import depart, intersect
from .operator import bin_directions

DT = torch.float64
DARK = -2                       # RelationRays.patch of a dark ray (-1: a ray that leaves the carrier: open space, an emitter)
FINE = 16                       # places per axis of a patch on which hidden parts are told apart


class Cells:
    """Cell numbering of a patch: spatial cell first, then direction bin, then the parts of the bin."""

    def __init__(self, bins, space=1, angle=1):
        self.bins, self.space, self.angle = int(bins), int(space), int(angle)
        self.places = self.space ** 2                               # spatial cells of a patch
        self.directions = self.bins * self.angle ** 2               # direction cells
        self.count = self.places * self.directions

    def index(self, bins, q):
        """Cell [n] of the addresses (bin [n], q [n, 4] in [0, 1])."""
        part = lambda x, n: (x * n).long().clamp(0, n - 1)
        place = part(q[:, 0], self.space) * self.space + part(q[:, 1], self.space)
        inside = part(q[:, 2], self.angle) * self.angle + part(q[:, 3], self.angle)
        return (place * self.bins + bins.long()) * self.angle ** 2 + inside

    def share(self, bin_projected):
        """[directions] share of every direction cell in the hemisphere's projected solid angle."""
        return (bin_projected / bin_projected.sum() / self.angle ** 2).repeat_interleave(self.angle ** 2)


class RelationRays:
    """Both addresses of the rays of one geometry. The rays of a patch are consecutive and every patch has the same
    sequence of bins ``bin_in`` [rays]; q_in [N, 4] uint8 is the place and direction in which a ray leaves, patch [N] the patch
    it reaches (or -1, DARK), bin_out and q_out its address there."""

    def __init__(self, bin_in, q_in, patch, bin_out, q_out):
        self.bin_in, self.q_in, self.patch, self.bin_out, self.q_out = bin_in, q_in, patch, bin_out, q_out
        self.rays = len(bin_in)
        self.patches = len(patch) // self.rays

    @staticmethod
    def coordinates(q):
        """The stored bytes (256 equal steps of [0, 1]) as the middle of their step."""
        return (q.float() + .5) / 256

    def state(self):
        return {k: getattr(self, k).cpu() for k in ("bin_in", "q_in", "patch", "bin_out", "q_out")}

    @classmethod
    def of(cls, state, device="cuda"):
        return cls(**{k: v.to(device) for k, v in state.items()})

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in (self.q_in, self.patch, self.bin_out, self.q_out))


def bin_order(carrier, rays):
    """[rays] direction bins of a patch's rays: every bin gets its share of the projected solid angle."""
    count = rays * carrier.bin_projected / carrier.bin_projected.sum()
    if not torch.allclose(count, count.round(), atol=1e-6) or count.min() < 1:
        raise ValueError(f"{rays} rays do not divide among the direction bins in proportion to their projected solid angle")
    return torch.repeat_interleave(torch.arange(carrier.NB, device=carrier.device), count.round().long())


STRATA = 4                      # spatial and angular strata per axis of the rays of one (patch, bin)


def ray_plan(patches, order, generator, device):
    """Where the rays of ``patches`` patches start and which part of their bin they take: (point [patches, rays] in the FINE x FINE
    places of a patch, part [patches, rays, 2] in the STRATA x STRATA parts of the bin). 16 consecutive rays of a bin start in the 4 x 4
    spatial strata, each in another part of the bin; the rays of a bin start in different places. Shifts are random per patch and bin."""
    n, per = STRATA ** 2, FINE // STRATA
    first = torch.searchsorted(order, order)                        # first ray of the same bin
    rank = torch.arange(len(order), device=device) - first          # number of the ray in its bin
    stratum, group = rank % n, rank // n
    draw = lambda high, at: torch.randint(0, high, (patches, len(order)), generator=generator, device=device)[:, at]
    turn = (stratum * 5 + draw(n, first + group * n)) % n           # 5 and 7 are odd: one-to-one maps of 16 numbers
    inner = (group * 7 + stratum * 3 + draw(per ** 2, first)) % per ** 2
    u, v = stratum // STRATA * per + inner // per, stratum % STRATA * per + inner % per
    return u * FINE + v, torch.stack((turn // STRATA, turn % STRATA), -1)


def trace_rays(adapter, carrier, rays=4096, seed=0, batch=1 << 21):
    """The rays of the current geometry (RelationRays on the carrier's device). The rays of a patch start at FINE x FINE points, one
    in every place of its area; mapping chart coordinates to a mesh costs more than tracing."""
    dev, P = carrier.device, carrier.NP
    order = bin_order(carrier, rays)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    byte = lambda x: (x.clamp(0, 1) * 256).floor().clamp(max=255).to(torch.uint8)
    N, points = P * rays, FINE ** 2
    q_in, q_out = (torch.zeros((N, 4), dtype=torch.uint8, device=dev) for _ in range(2))
    reached, bin_out = torch.full((N,), -1, dtype=torch.int32, device=dev), torch.zeros(N, dtype=torch.uint8, device=dev)
    place = torch.arange(points, device=dev)
    place = torch.stack((place // FINE, place % FINE), -1)
    step = max(1, batch // rays)
    for p0 in range(0, P, step):
        m = min(step, P - p0)
        uv = (place + torch.rand((m, points, 2), generator=gen, dtype=DT, device=dev)).view(-1, 2) / FINE
        origin, normal, tangent, uv = _frames(carrier, torch.arange(p0, p0 + m, device=dev).repeat_interleave(points), uv)
        start, part = ray_plan(m, order, gen, dev)
        start = (start + torch.arange(m, device=dev)[:, None] * points).view(-1)
        inside = ((part + torch.rand((m, rays, 2), generator=gen, dtype=DT, device=dev)) / STRATA).view(-1, 2)
        local = bin_directions(carrier.nz, carrier.nphi, order.repeat(m), inside[:, 0], inside[:, 1])
        t, n, point = tangent[start], normal[start], origin[start]
        w = t * local[:, :1] + torch.linalg.cross(n, t) * local[:, 1:2] + n * local[:, 2:]
        si, index, valid = intersect(adapter, depart(point, w, torch.ones_like(point)))
        met = valid.torch().bool()
        dark = met & ((to_torch3(si.n) * w).sum(-1) >= 0)                           # the back of a surface
        dark |= ~_returns(adapter, carrier, torch.arange(p0, p0 + m, device=dev).repeat_interleave(rays), point, w, si)
        rows = torch.nonzero(met & ~dark)[:, 0]
        first = p0 * rays
        q_in[first:first + len(w)] = byte(torch.cat((uv[start], inside), 1))
        reached[first:first + len(w)][dark] = DARK
        if len(rows):
            j, b, qj, _ = carrier.address(index_torch(index)[rows], to_torch3(si.p)[rows], -w[rows], index_torch(si.prim_index)[rows])
            reached[first + rows], bin_out[first + rows], q_out[first + rows] = j.to(torch.int32), b.to(torch.uint8), byte(qj)
        del si, index, valid
    release_device_memory()
    return RelationRays(order.to(torch.uint8), q_in, reached, bin_out, q_out)


def places_seen(rays, carrier):
    """[P, 16, NB] int32: what a ray from each of the 4 x 4 places of a patch meets in each direction bin: the number of a patch, P where it leaves
    the carrier (open space, an emitter), P + 1 where it is dark. The first 16 rays of a bin start in the 4 x 4 places in their order (ray_plan)."""
    n, order = STRATA ** 2, rays.bin_in.long()
    first = torch.searchsorted(order, torch.arange(carrier.NB, device=order.device))
    if int(torch.bincount(order, minlength=carrier.NB).min()) < n:
        raise ValueError(f"every direction bin needs {n} rays")
    reached = rays.patch.view(rays.patches, rays.rays)[:, (first + torch.arange(n, device=order.device)[:, None]).view(-1)]
    return torch.where(reached >= 0, reached, rays.patches - 1 - reached).view(rays.patches, n, carrier.NB)


def _frames(carrier, patch, uv):
    """(point, normal, tangent, chart coordinates) of the draws uv [n, 2], uniform on the unit square and meant uniform in area."""
    q = torch.cat((uv, torch.zeros_like(uv)), 1)
    if hasattr(carrier, "uniform_q"):
        q = carrier.uniform_q(patch, q)
    along = torch.full_like(patch, carrier.nphi // 2)               # the direction with cosine and azimuth zero: the tangent
    point, normal, tangent = carrier.rays(patch, along, q)
    return point, normal, tangent, q[:, :2]


def _returns(adapter, carrier, patch, point, w, si, tolerance=1e-3):
    """[n] whether a packet sent back along each ray from what the ray met (from one unit away where it met nothing) arrives at
    the point where the ray started, on the surface of its patch."""
    far = torch.where(si.is_valid().torch().bool()[:, None], to_torch3(si.p).to(DT), point + w)
    back, index, valid = intersect(adapter, depart(far, -w, torch.ones_like(point)))
    same = valid.torch().bool() & (index_torch(index) == carrier.patch_surface[patch])
    return same & ((to_torch3(back.p).to(DT) - point).norm(dim=1) < tolerance)


def exposed_places(held, open_):
    """[P, FINE, FINE] share of every place of a patch that is not hidden, from the numbers of its rays ``held`` and of those that
    are not dark. A place next to a hidden one may be hidden in part: it counts by its share of open rays against the places of
    the patch that are neither hidden nor next to one."""
    hidden = (held > 0) & (open_ == 0)
    near = torch.nn.functional.max_pool2d(hidden.float()[:, None], 3, 1, 1)[:, 0] > 0
    share = open_ / held.clamp_min(1.)
    clear = (~near & (held > 0)).float()
    usual = (share * clear).sum((1, 2)) / clear.sum((1, 2)).clamp_min(1.)
    usual = torch.where(clear.sum((1, 2)) > 0, usual, torch.ones_like(usual)).clamp_min(1e-6)
    return torch.where(near, (share / usual[:, None, None]).clamp(max=1.), torch.ones_like(share))


class _Exchange(torch.autograd.Function):
    """y[row] += value x[col], y[col] += value x[row]: a symmetric product, its own transpose. (On an RTX 3090 one of the two sums
    takes 4 ms for 14 M entries and three channels, the library's CSR product 120 ms.)"""

    @staticmethod
    def apply_to(x, row, col, value):
        y = torch.zeros_like(x).index_add_(0, row, torch.index_select(x, 0, col).mul_(value[:, None]))        # in place: 0.4 GB less on BMW27
        return y.index_add_(0, col, torch.index_select(x, 0, row).mul_(value[:, None]))

    @staticmethod
    def forward(ctx, x, row, col, value):
        ctx.entries = row, col, value
        return _Exchange.apply_to(x, row, col, value)

    @staticmethod
    def backward(ctx, g):
        return _Exchange.apply_to(g, *ctx.entries), None, None, None


def cell_areas(carrier, space, points=1024):
    """[P, space^2] share of every patch's area in its spatial cells (charts need not be uniform in area along their u axis)."""
    P, dev = carrier.NP, carrier.device
    along = torch.full((P, space), 1. / space, dtype=torch.float32, device=dev)
    if getattr(carrier, "uniform_q", None) is not None and not getattr(carrier, "uniform_measure", False) and space > 1:
        u = (torch.arange(points, dtype=DT, device=dev) + .5) / points
        for p0 in range(0, P, 4096):
            patch = torch.arange(p0, min(p0 + 4096, P), device=dev)
            q = torch.full((len(patch) * points, 4), .5, dtype=DT, device=dev)
            q[:, 0] = u.repeat(len(patch))
            at = (carrier.uniform_q(patch.repeat_interleave(points), q)[:, 0] * space).long().clamp(0, space - 1)
            count = torch.zeros((len(patch) * space,), device=dev)
            count.index_add_(0, torch.arange(len(patch), device=dev).repeat_interleave(points) * space + at, torch.ones(len(at), device=dev))
            along[patch] = count.view(-1, space) / points
    return (along[:, :, None] / space).expand(P, space, space).reshape(P, -1)


OVER = 3.                       # a direction cell hands on at most this many times its light because of the noise of its rays


class CellRelation:
    """K of the module text over the cells of all patches, as entries (row, col, value): value = rays from row to col / (r + r'). An
    entry stands for both of its places in K.

    measure [P, cells]: area times projected solid angle of every cell. exposed [P, places]: the share of a spatial cell that is
    not hidden. leaving [P, cells]: what the light a cell returns is divided by to give its radiance: its exposed measure, and
    not less than a third (OVER) of what K hands on, so that a direction cell met by few rays cannot multiply light."""

    def __init__(self, rays, cells, carrier, batch=1 << 24):
        dev = rays.patch.device
        self.cells, self.P = cells, rays.patches
        P, n = rays.patches, rays.patches * cells.count
        self.n = n
        per, order = rays.rays, rays.bin_in.long()
        if batch % per:
            raise ValueError("a batch holds whole patches")
        fine, omega = Cells(1, FINE, 1), float(carrier.bin_projected.sum())
        self.density = (per / (carrier.patch_area * omega)).to(torch.float32)       # r: rays per unit of exchange, by patch
        held, open_ = (torch.zeros(P * fine.places, dtype=torch.float32, device=dev) for _ in range(2))
        rows, cols, weights = [], [], []
        for i in range(0, len(rays.patch), batch):                  # rays between the same two cells are one entry
            sl = slice(i, min(i + batch, len(rays.patch)))
            index = torch.arange(sl.start, sl.stop, device=dev)
            p, b, q = index // per, order[index % per], rays.coordinates(rays.q_in[sl])
            at = p * fine.places + fine.index(torch.zeros_like(b), q)
            held.index_add_(0, at, torch.ones(len(p), device=dev))
            open_.index_add_(0, at, (rays.patch[sl] != DARK).float())
            ok = rays.patch[sl] >= 0
            row = (p * cells.count + cells.index(b, q))[ok]
            col = rays.patch[sl][ok].long() * cells.count + cells.index(rays.bin_out[sl][ok], rays.coordinates(rays.q_out[sl][ok]))
            key, count = torch.unique(row * n + col, return_counts=True)
            row, col = key // n, key % n
            rows.append(row.to(torch.int32))
            cols.append(col.to(torch.int32))
            weights.append(count / (self.density[row // cells.count] + self.density[col // cells.count]))
        self.row, self.col, self.value = torch.cat(rows), torch.cat(cols), torch.cat(weights).to(torch.float32)
        del rows, cols, weights
        share = cells.share(carrier.bin_projected).to(torch.float32)
        area = cell_areas(carrier, cells.space) * carrier.patch_area.to(torch.float32)[:, None] * omega
        self.measure = (area[:, :, None] * share).view(P, cells.count)
        middle = (torch.arange(FINE, device=dev) + .5) / FINE       # the places of the fine grid in the cells
        q = torch.stack(torch.meshgrid(middle, middle, indexing="ij"), -1).view(-1, 2).repeat(1, 2)
        at = Cells(1, cells.space, 1).index(torch.zeros(len(q), dtype=torch.long, device=dev), q)
        within = lambda v: torch.zeros((P, cells.places), device=dev).index_add_(1, at, v.reshape(P, -1))
        held, open_ = held.view(P, FINE, FINE), open_.view(P, FINE, FINE)
        handed = self.exchange(torch.ones((P, cells.count, 1), device=dev)).view(P, cells.places, cells.directions)
        seen = (handed.sum(2) / area).clamp(max=1.)                 # rays of others may meet a small exposed part that no own ray left
        self.exposed = torch.maximum(within(held * exposed_places(held, open_)) / within(held).clamp_min(1.), seen)
        self.leaving = torch.maximum(self.measure.view(handed.shape) * self.exposed[:, :, None], handed / OVER).view(P, cells.count)

    def exchange(self, L):
        """Flux arriving [P, cells, channels] for the radiance L [P, cells, channels] that leaves."""
        return _Exchange.apply(L.reshape(self.n, -1), self.row, self.col, self.value).view(L.shape)

    def radiance(self, flux):
        """Radiance [P, cells, channels] of the flux that leaves the cells."""
        return flux / self.leaving.clamp_min(1e-30)[..., None]

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in (self.row, self.col, self.value))
