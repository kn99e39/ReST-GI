"""Exposure of the carrier's surfaces: the part of a patch that another surface lies on.

Where an object rests on a surface (a box on a floor, a gap far narrower than the node spacing), no light reaches the
part of the surface under it. The irradiance therefore steps to zero along the object's outline, inside a patch, and
a state's spatial hats cannot hold a step: a node whose hat is half under the object holds the flux of the exposed
half, and its lumped value (the flux over the whole hat) is half the irradiance beside the object. Read at the first
hit that is a dark band of one node spacing around every resting object; in the link coupling the same value is the
sender's radiance, so the surface beside the object also sends too little (WL146E, cushion room: floor within 8
pixels of the cube 3.6 % of the image mean too dark).

The exposure e(y) of a surface point is 0 (covered) or 1. A point is covered where
- the ray along the normal meets a surface within ``reach`` times the square root of the patch area (0.18 of the
  spacing of the 7 nodes of an incident state at the default): a gap under an object. Under a plane that rises at the
  angle b from the point the irradiance is (1 - cos b) / 2 of the open one, so what this leaves out is dark where the
  cover is flat (a box 1 cm over a floor: 7 % at 1.7 cm under its edge) and small where it is steep; or
- the point just above it lies inside a solid primitive of the carrier (sphere, box) of another surface: an object
  that stands on the surface without a gap.
It is sampled on a regular grid of every patch at the carrier's current poses. With it the covered part is left out
of the patch:

  mass(n)           exposed share of the hat of every spatial node: int hat e dA / int hat dA
  pushed(s_in, s_out)  the same for the nodes of an outgoing state that is a response to an incident one: the exposed
                    volumes of the incident nodes carried through the plain spatial weights
                    (coflo.transport.material_readout.plain_weights), over the plain volumes carried the same way. A
                    uniform irradiance on the exposed part gives exactly these shares, so a state divided by them reads
                    that irradiance as itself
  cell_means(level, n)  mean of each hat over the exposed part of each cell of a patch: where the flux that arrives on
                    a cell lands, and the weights of a cell's mean radiance

``normalise`` divides the moments of an outgoing state by the pushed shares (the state then is the radiance of the
exposed part; nodes with next to no exposed share take the value of their exposed neighbours). The link coupling
(coflo.transport.link_coupling) takes an Exposure for its sender radiance and its deposit.

After a rigid edit only the patches of the moved surfaces and those that a moved surface can lie on, before or after the
edit, are sampled again (``update``), and the shares above are made for the patches whose cover has changed. Geometry
that is not a surface of the carrier (an emitting surface) is reported by ``disturb`` when it moves.

What it does not do: a mesh that stands on a surface without a gap is not seen as a solid (the ray test starts just
above the surface, inside the mesh). The traced coupling (coflo.transport.coupling.couple) does not use it.
"""

import drjit as dr
import mitsuba as mi
import torch

from ..physical.carrier_points import carrier_points
from ..physical.interop import array, bool_torch
from .links import rest_frames, rest_poses

DT = torch.float64
LANES = 1 << 22                         # points of a kernel pass


def _hats(size, u):
    """[size, n]: hat functions of a lattice axis with ``size`` nodes at the points u."""
    index = torch.arange(size, dtype=DT, device=u.device)
    return (1 - (u[None, :] * (size - 1) - index[:, None]).abs()).clamp_min(0)


class Exposure:
    """Exposure of every patch of a carrier at its current poses (see the module text).

    cover(point [N, 3], direction [N, 3], reach [N]) -> bool [N]: whether the ray that leaves the point meets a
    surface within reach (coflo.physical.tracing.surface_cover; where it has a form for kernels, cover.inside, and no surface
    of the carrier is a mesh, the samples are made in one kernel). skip: patches that are left as fully exposed (a bool
    [NP] mask)."""

    LIFT = 1e-3                          # x sqrt(patch area): how far above the surface the solids are asked

    def __init__(self, carrier, cover, grid=48, reach=0.03, floor=0.15, skip=None, scout=12):
        """grid: samples a side of a patch. scout: the grid that is asked first on every patch where the full grid is too
        much for all of them (samples on tensors, or more than LANES points); only the patches with a covered point on it
        are then sampled on the full grid (a covered part smaller than a scout cell is missed)."""
        self.car, self.cover, self.grid, self.reach, self.floor = carrier, cover, int(grid), float(reach), float(floor)
        self.skip, self.scout = skip, int(scout)
        self.revision, self._poses, self._disturbed, self._cache = None, None, [], {}
        self._rest = {}                                                         # what belongs to grid, lattices and charts
        self._charts = carrier_points(carrier, torch.arange(carrier.NP, device=carrier.device)) if hasattr(cover, "inside") else None
        if self._charts is not None:
            self._size = array(mi.Float, torch.sqrt(carrier.patch_area).float())
            self._surface = mi.UInt32(array(mi.Int32, carrier.patch_surface.to(torch.int32)))
        self._bounds()
        self.update()

    def _bounds(self, n=9):
        """In the surfaces' rest frames: a ball around every patch and a box around every surface (from n x n points a patch,
        with 5 % more), and the chart's density at the grid's columns."""
        car = self.car
        dev, NP = car.device, car.NP
        g = torch.arange(n, dtype=DT, device=dev) / (n - 1)
        x = rest_frames(car, torch.arange(NP, device=dev).repeat_interleave(n * n), g.repeat_interleave(n).repeat(NP), g.repeat(n * NP))[0].view(NP, n * n, 3)
        low, high = x.amin(1), x.amax(1)
        self._centre = (low + high) / 2
        self._radius = 1.05 * (x - self._centre[:, None]).norm(dim=-1).amax(1)
        low, high = (torch.stack([fold(v[car.patch_surface == s]) for s in range(len(car.specs))])
                     for v, fold in ((low, lambda x: x.amin(0)), (high, lambda x: x.amax(0))))
        self._box = (low + high) / 2, 1.05 * (high - low) / 2
        self._density = None                                                    # [NP, G]
        if not getattr(car, "uniform_measure", True):
            G = self.grid
            q = torch.full((NP * G, 4), .5, dtype=DT, device=dev)
            q[:, 0] = ((torch.arange(G, dtype=DT, device=dev) + .5) / G).repeat(NP)
            self._density = car.chart_density(torch.arange(NP, device=dev).repeat_interleave(G), q).view(NP, G).clamp_min(0)

    def disturb(self, kind, to_world):
        """A shape that is not a surface of the carrier (an emitting surface) has left or taken this place: ``kind`` as in
        SurfaceSpec, to_world: its pose."""
        m = torch.as_tensor(to_world, dtype=DT, device=self.car.device).clone()
        size = m[:3, :3].norm(dim=0)
        m[:3, :3] /= size
        if kind == "rect":
            size[2] = 0.
        self._disturbed.append((torch.linalg.inv(m), size))
        self.revision = None

    def _touched(self, poses):
        """[NP] bool: the patches whose cover can differ from the one at the last update: those of moved surfaces, and those
        within reach of a moved thing's box where it was or where it is."""
        car, before = self.car, self._poses
        if before is None:
            return torch.ones(car.NP, dtype=torch.bool, device=car.device)
        s = car.patch_surface
        moved = (poses != before).flatten(1).any(1)
        x = torch.einsum("pij,pj->pi", poses[s, :3, :3], self._centre) + poses[s, :3, 3]
        room = self._radius + self.reach * torch.sqrt(car.patch_area) + 1e-6
        out = moved[s]
        middle, half = self._box
        boxes = [(torch.linalg.inv(at[k]), middle[k], half[k]) for k in torch.nonzero(moved)[:, 0].tolist() for at in (before, poses)]
        boxes += [(inverse, torch.zeros_like(size), size) for inverse, size in self._disturbed]
        for inverse, centre, size in boxes:
            y = x @ inverse[:3, :3].T + inverse[:3, 3] - centre
            out = out | ((y.abs() - size).clamp_min(0).norm(dim=-1) <= room)
        return out

    def _sample(self, patches, G):
        """[len(patches), G * G] bool: the covered points of a G x G grid (cell midpoints, u index first)."""
        if self._charts is not None and len(patches):
            return torch.cat([self._sample_in_kernel(p, G) for p in patches.split(max(1, LANES // (G * G)))])
        car = self.car
        dev = car.device
        c = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        covered = torch.zeros((len(patches), G * G), dtype=torch.bool, device=dev)
        q = torch.stack((c.repeat_interleave(G), c.repeat(G), torch.full((G * G,), .5, dtype=DT, device=dev),
                         torch.full((G * G,), .5, dtype=DT, device=dev)), -1)
        step = max(1, (1 << 21) // (G * G))
        solids = [(i, car._matrices[i][1]) for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]
        for p0 in range(0, len(patches), step):
            p = patches[p0:p0 + step].repeat_interleave(G * G)
            x, n, _ = car.rays(p, torch.zeros_like(p), q.repeat(len(p) // (G * G), 1))
            size = torch.sqrt(car.patch_area[p])
            hit = self.cover(x, n, self.reach * size)
            above = x + n * (self.LIFT * size)[:, None]
            for i, inverse in solids:                                            # an object that stands on the surface
                local = above @ inverse[:3, :3].T + inverse[:3, 3]
                inside = (local.norm(dim=-1) < 1) if car.specs[i].kind == "sphere" else (local.abs() < 1).all(-1)
                hit |= inside & (car.patch_surface[p] != i)
            covered[p0:p0 + step] = hit.view(-1, G * G)
        return covered

    def _sample_in_kernel(self, patches, G):
        """_sample with a lane a point."""
        F, U, car, n = mi.Float, mi.UInt32, self.car, G * G
        solids = [(i, s.kind == "sphere") for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]
        into = array(F, torch.stack([car._matrices[i][1][:3] for i, _ in solids]).float()) if solids else None
        lane = dr.arange(U, len(patches) * n)
        k = lane // n
        at = lane - k * n
        i = at // G
        patch = dr.gather(U, U(array(mi.Int32, patches.to(torch.int32))), k)
        x, normal = self._charts(patch, (F(i) + .5) / G, (F(at - i * G) + .5) / G)
        size = dr.gather(F, self._size, patch)
        hit = self.cover.inside(x, normal, self.reach * size)
        above, own = x + normal * (self.LIFT * size), dr.gather(U, self._surface, patch)
        for row, (surface, ball) in enumerate(solids):                           # an object that stands on the surface
            m = [dr.gather(F, into, row * 12 + c) for c in range(12)]
            y = [m[a] * above.x + m[a + 1] * above.y + m[a + 2] * above.z + m[a + 3] for a in (0, 4, 8)]
            inside = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] < 1 if ball else (dr.abs(y[0]) < 1) & (dr.abs(y[1]) < 1) & (dr.abs(y[2]) < 1)
            hit |= inside & dr.neq(own, surface)
        return bool_torch(hit).view(len(patches), n)

    def update(self):
        """Bring the exposure to the carrier's current poses. Returns True when patches were sampled."""
        car, G = self.car, self.grid
        if self.revision == car.pose_revision:
            return False
        dev, NP = car.device, car.NP
        poses = rest_poses(car)
        ask = self._touched(poses)
        if self.skip is not None:
            ask = ask & ~self.skip
        some = torch.nonzero(ask)[:, 0]
        first = self._poses is None
        self._poses, self._disturbed, self.revision = poses, [], car.pose_revision
        if not first and not len(some):
            return False
        if 0 < self.scout < G and (self._charts is None or len(some) * G * G > LANES):
            some = some[self._sample(some, self.scout).any(1)]
        found = self._sample(some, G)
        on = torch.nonzero(found.any(1))[:, 0]
        some, found = some[on], found[on]
        share = torch.zeros(NP, dtype=DT, device=dev) if first else torch.where(ask, torch.zeros_like(self.exposed), 1 - self.exposed)
        share[some] = found.double().mean(1)
        earlier = None if first else (self.row, self.e)
        self.partial = torch.nonzero((share > 0) & (share < 1))[:, 0]           # patches with a covered part
        self.hidden = torch.nonzero(share == 1)[:, 0]                           # patches that are covered entirely
        at = torch.full((NP,), -1, dtype=torch.long, device=dev)
        at[some] = torch.arange(len(some), device=dev)
        now = at[self.partial]
        self.e = torch.empty((len(self.partial), G, G), dtype=torch.bool, device=dev)       # [partial, G (u), G (v)]
        self.e[now >= 0] = ~found[now[now >= 0]].view(-1, G, G)
        same = torch.full_like(self.partial, -1)                                # the patch's row before, where its cover is the same
        if not first:
            row, e = earlier
            rest = torch.nonzero(now < 0)[:, 0]
            self.e[rest] = e[row[self.partial[rest]]]
            was = row[self.partial]
            k = torch.nonzero(was >= 0)[:, 0]
            k = k[(self.e[k] == e[was[k]]).flatten(1).all(1)]
            same[k] = was[k]
        self._new, self._kept = torch.nonzero(same < 0)[:, 0], torch.nonzero(same >= 0)[:, 0]
        self._from = same[self._kept]
        self.row = torch.full((NP,), -1, dtype=torch.long, device=dev)
        self.row[self.partial] = torch.arange(len(self.partial), device=dev)
        self.exposed = 1 - share                                                # [NP] exposed share of the patch's chart
        self.involved = share > 0                                               # [NP] patches with any covered point
        self._hidden = share == 1
        self._points = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        self._earlier, self._cache = self._cache, {}
        return True

    def _made(self, key, make):
        """make(rows) for all patches with a covered part, kept until the next update and, for the patches whose cover is
        then the same, beyond it."""
        if key not in self._cache:
            old = self._earlier.get(key)
            if old is None or not len(self._kept):
                out = make(torch.arange(len(self.partial), device=self.car.device))
            elif not len(self._new):
                out = old[self._from]
            else:
                out = old.new_empty((len(self.partial),) + old.shape[1:])
                out[self._kept] = old[self._from]
                out[self._new] = make(self._new)
            self._cache[key] = out
        return self._cache[key]

    def _once(self, key, make):
        """make(), kept for good: what belongs to the grid, the lattices and the charts."""
        if key not in self._rest:
            self._rest[key] = make()
        return self._rest[key]

    def _weights(self, rows):
        """Area weight of the grid points of these partial patches with the exposure, [rows, G, G]: the chart's density along u
        (1 on uniform charts) where they are exposed."""
        e = self.e[rows].to(DT)
        return e if self._density is None else e * self._density[self.partial[rows]][:, :, None]

    def _of(self, rows, table):
        """The rows of a table [NP or 1, ..] of the charts for these partial patches (one row for all on uniform charts)."""
        return table if len(table) == 1 else table[self.partial[rows]]

    def __bool__(self):
        return bool(len(self.partial))

    def state(self):
        """The cover of every patch as it is now, for ``changed``."""
        return self.exposed, self.row, self.e

    def changed(self, before):
        """[NP] bool: the patches whose covered part is not what it was in ``before`` (an earlier ``state()``)."""
        exposed, row, e = before
        out = exposed != self.exposed
        both = torch.nonzero((row >= 0) & (self.row >= 0) & ~out)[:, 0]
        out[both] = (e[row[both]] != self.e[self.row[both]]).flatten(1).any(1)
        return out

    def _volumes(self, n, rows):
        """(exposed, whole) hat volumes of the n x n nodes of these partial patches, [rows, n * n] each (whole: one row for
        all on uniform charts)."""
        def rest():
            h = _hats(n, self._points)
            along = h.sum(1)[None] if self._density is None else self._density @ h.T
            return h, (along[:, :, None] * h.sum(1)[None, None]).flatten(1)
        h, whole = self._once(("volumes", n), rest)
        return (h @ self._weights(rows) @ h.T).reshape(len(rows), n * n), self._of(rows, whole)

    def mass(self, n):
        """[partial, n * n]: exposed share of every hat (node = u index * n + v index); 0 for a hat without area."""
        def make(rows):
            exposed, whole = self._volumes(n, rows)
            return torch.where(whole > 0, exposed / whole.clamp_min(1e-300), torch.zeros_like(whole))
        return self._made(("mass", n), make)

    def pushed(self, s_in, s_out):
        """[partial, s_out * s_out]: exposed share of the outgoing nodes of a response to an incident (s_in) state."""
        def make(rows):
            from .material_readout import plain_weights
            W0 = self._once(("plain", s_in, s_out), lambda: plain_weights(s_in, s_out, self.car.device, DT))
            exposed, whole = self._volumes(s_in, rows)
            top, bottom = exposed @ W0.T, whole @ W0.T
            return torch.where(bottom > 0, top / bottom.clamp_min(1e-300), torch.zeros_like(bottom))
        return self._made(("pushed", s_in, s_out), make)

    def cell_means(self, level, n):
        """[partial, 4^level, n * n] (float32): mean of every hat over the exposed part of each cell of a patch at a
        level (cells in (i, j) order, i along u), under the chart's area density; a cell without exposed area takes
        the mean over the whole cell. Rows sum to one."""
        m, G, dev = 1 << level, self.grid, self.car.device
        sub = max(2, -(-G // m))                                                 # grid points per cell and axis
        K = m * sub

        def rest():
            u = (torch.arange(K, dtype=DT, device=dev) + .5) / K
            at = (u * G).long().clamp_max(G - 1)                                 # nearest sample of the exposure
            hats = torch.zeros((K, m, n), dtype=DT, device=dev)                  # every point under the hats, in its cell's column
            hats[torch.arange(K, device=dev), torch.arange(K, device=dev) // sub] = _hats(n, u).T
            mean = hats.sum(0) / sub                                             # of the hats over whole cells: along v, and along u
            along = mean[None]
            if self._density is not None:
                d = self._density[:, at]
                total = d.view(-1, m, sub).sum(2)[..., None]
                along = torch.where(total > 0, (d @ hats.view(K, -1)).view(-1, m, n) / total.clamp_min(1e-300), along)
            return at[:, None], at, hats.view(K, -1), (along[:, :, None, :, None] * mean[None, None, :, None, :])

        def make(rows):
            i, j, hats, whole = self._once(("cells", level, n), rest)
            out = torch.empty((len(rows), m * m, n * n), dtype=torch.float32, device=dev)
            for some in torch.arange(len(rows), device=dev).split(max(1, (1 << 24) // (m * n) ** 2)):
                w = self._weights(rows[some])[:, i, j]                           # [P, K, K]
                total = w.view(-1, m, sub, m, sub).sum((2, 4))[..., None, None]
                top = (hats.T @ w @ hats).view(-1, m, n, m, n).transpose(2, 3)
                out[some] = torch.where(total > 0, top / total.clamp_min(1e-300), self._of(rows[some], whole)).reshape(-1, m * m, n * n).float()
            return out
        return self._made(("cells", level, n), make)

    def covered(self, patch, u, v):
        """Whether the points (patch, u, v) are covered (bool, the shape of the arguments). Patches beyond the
        carrier's (a relation's carrier that holds emitting surfaces after them) are exposed."""
        G, NP = self.grid, self.car.NP
        inside = patch < NP
        p = patch.clamp_max(NP - 1)
        row = self.row[p]
        iu = (u * G).long().clamp(0, G - 1)
        iv = (v * G).long().clamp(0, G - 1)
        out = self._hidden[p] & inside
        on = (row >= 0) & inside
        if len(self.partial):
            out = out | (on & ~self.e[row.clamp_min(0), iu, iv])
        return out

    def normalise(self, values, s_in, s_out, patches=None, keep=None):
        """In place on the moments of an outgoing (s_out) state that is a response to an incident (s_in) state:
        values [rows, NB, s_out^2, NA, 3] for all carrier patches, or for ``patches`` (one row each). Every node's
        moment is divided by its pushed share; a node whose share is under ``floor`` takes the mean radiance of the
        nodes around it that have more, weighted by their exposed volumes. keep: a bool [NP] mask of the patches this
        applies to (default: all). Returns values."""
        if not len(self.partial):
            return values
        car = self.car
        rows_patch = torch.arange(car.NP, device=car.device) if patches is None else patches
        r = self.row[rows_patch]
        if keep is not None:
            r = torch.where(keep[rows_patch], r, torch.full_like(r, -1))
        rows = torch.nonzero(r >= 0)[:, 0]
        if not len(rows):
            return values
        M = self.operator(s_in, s_out)
        for c0 in range(0, len(rows), 64):
            k = rows[c0:c0 + 64]
            values[k] = torch.einsum("pjk,pbkax->pbjax", M[r[k]], values[k].to(M.dtype)).to(values.dtype)
        return values

    def operator(self, s_in, s_out):
        """[partial, s_out^2, s_out^2] (float32): ``normalise`` as a matrix on the spatial nodes of a patch."""
        share = self.pushed(s_in, s_out)
        return self._made(("operator", s_in, s_out), lambda rows: self._spread_shares(share[rows], s_out))

    def _spread_shares(self, share, S):
        """The matrices of ``operator`` for patches with these exposed shares [n, S * S]."""
        def rest():
            dev = self.car.device
            axis = torch.full((S,), 1 / (S - 1), dtype=DT, device=dev)
            axis[0] *= .5
            axis[-1] *= .5
            line = torch.arange(S, device=dev)
            near = ((line[:, None] - line).abs() <= 1).to(DT)                    # the same node or the next one along an axis
            eye = torch.eye(S * S, dtype=DT, device=dev)
            return (axis[:, None] * axis[None, :]).reshape(-1), eye, torch.kron(near, near) - eye
        volume, eye, around = self._once(("spread", S), rest)
        live = share >= self.floor
        num = eye[None] * live[:, :, None]                                       # [n, node, source node]
        den = share * volume[None] * live
        for _ in range(S - 1):                                                   # grow from the nodes that have a share: the whole patch
            empty = den <= 0
            num = torch.where(empty[:, :, None], around @ num, num)
            den = torch.where(empty, den @ around, den)
        return (torch.where((den > 0)[:, :, None], num / den.clamp_min(1e-300)[:, :, None], torch.zeros_like(num)) * volume[None, :, None]).float()
