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

What it does not do: a mesh that stands on a surface without a gap is not seen as a solid (the ray test starts just
above the surface, inside the mesh). The traced coupling (coflo.transport.coupling.couple) does not use it.
"""

import torch

DT = torch.float64


def _hats(size, u):
    """[size, n]: hat functions of a lattice axis with ``size`` nodes at the points u."""
    index = torch.arange(size, dtype=DT, device=u.device)
    return (1 - (u[None, :] * (size - 1) - index[:, None]).abs()).clamp_min(0)


class Exposure:
    """Exposure of every patch of a carrier at its current poses (see the module text).

    cover(point [N, 3], direction [N, 3], reach [N]) -> bool [N]: whether the ray that leaves the point meets a
    surface within reach (coflo.physical.tracing.surface_cover). skip: patches that are left as fully exposed (a bool
    [NP] mask)."""

    LIFT = 1e-3                          # x sqrt(patch area): how far above the surface the solids are asked

    def __init__(self, carrier, cover, grid=48, reach=0.03, floor=0.15, skip=None, scout=12):
        """grid: samples a side of a patch. scout: the grid that is asked first on every patch; only the patches
        with a covered point on it are sampled on the full grid (a covered part smaller than a scout cell is
        missed)."""
        self.car, self.cover, self.grid, self.reach, self.floor = carrier, cover, int(grid), float(reach), float(floor)
        self.skip, self.scout = skip, int(scout)
        self.revision = None
        self.update()

    def _sample(self, patches, G):
        """[len(patches), G * G] bool: the covered points of a G x G grid (cell midpoints, u index first)."""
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

    def update(self):
        """Sample the exposure at the carrier's current poses. Returns True when it was sampled anew."""
        car, G = self.car, self.grid
        if self.revision == car.pose_revision:
            return False
        dev, NP = car.device, car.NP
        c = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        every = torch.arange(NP, device=dev)
        if self.skip is not None:
            every = every[~self.skip]
        if self.scout and self.scout < G:
            every = every[self._sample(every, self.scout).any(1)]
        found = self._sample(every, G)
        share = torch.zeros(NP, dtype=DT, device=dev)
        share[every] = found.double().mean(1)
        self.partial = torch.nonzero((share > 0) & (share < 1))[:, 0]           # patches with a covered part
        self.hidden = torch.nonzero(share == 1)[:, 0]                           # patches that are covered entirely
        at = torch.full((NP,), -1, dtype=torch.long, device=dev)
        at[every] = torch.arange(len(every), device=dev)
        self.e = (~found[at[self.partial]]).view(-1, G, G)                      # [partial, G (u), G (v)]
        self.row = torch.full((NP,), -1, dtype=torch.long, device=dev)
        self.row[self.partial] = torch.arange(len(self.partial), device=dev)
        self.exposed = 1 - share                                                # [NP] exposed share of the patch's chart
        self.involved = share > 0                                               # [NP] patches with any covered point
        self._hidden = share == 1
        self._points = c
        # area weight of the grid points: the chart's density along u (1 on uniform charts) times the exposure
        w = self.e.to(DT)
        self._density = None
        if len(self.partial) and not getattr(car, "uniform_measure", True):
            p = self.partial.repeat_interleave(G)
            qq = torch.full((len(p), 4), .5, dtype=DT, device=dev)
            qq[:, 0] = c.repeat(len(self.partial))
            self._density = car.chart_density(p, qq).view(-1, G).clamp_min(0)
            w = w * self._density[:, :, None]
        self._weight = w
        self._cache = {}
        self.revision = car.pose_revision
        return True

    def __bool__(self):
        return bool(len(self.partial))

    def _plain(self):
        """The area weight of the grid points without the exposure, [partial, G, G]."""
        one = torch.ones_like(self._weight)
        return one if self._density is None else one * self._density[:, :, None]

    def _volumes(self, n):
        """(exposed, whole) hat volumes of the n x n nodes of the partial patches, [partial, n * n] each."""
        h = _hats(n, self._points)
        fold = lambda w: torch.einsum("ia,jb,pab->pij", h, h, w).reshape(len(w), n * n)
        return fold(self._weight), fold(self._plain())

    def mass(self, n):
        """[partial, n * n]: exposed share of every hat (node = u index * n + v index); 0 for a hat without area."""
        key = ("mass", n)
        if key not in self._cache:
            exposed, whole = self._volumes(n)
            self._cache[key] = torch.where(whole > 0, exposed / whole.clamp_min(1e-300), torch.zeros_like(whole))
        return self._cache[key]

    def pushed(self, s_in, s_out):
        """[partial, s_out * s_out]: exposed share of the outgoing nodes of a response to an incident (s_in) state."""
        key = ("pushed", s_in, s_out)
        if key not in self._cache:
            from .material_readout import plain_weights
            W0 = plain_weights(s_in, s_out, self.car.device, DT)
            exposed, whole = self._volumes(s_in)
            top, bottom = exposed @ W0.T, whole @ W0.T
            self._cache[key] = torch.where(bottom > 0, top / bottom.clamp_min(1e-300), torch.zeros_like(bottom))
        return self._cache[key]

    def cell_means(self, level, n):
        """[partial, 4^level, n * n] (float32): mean of every hat over the exposed part of each cell of a patch at a
        level (cells in (i, j) order, i along u), under the chart's area density; a cell without exposed area takes
        the mean over the whole cell. Rows sum to one."""
        key = ("cells", level, n)
        if key not in self._cache:
            m, G, P = 1 << level, self.grid, len(self.partial)
            sub = max(2, -(-G // m))                                             # grid points per cell and axis
            K = m * sub
            u = (torch.arange(K, dtype=DT, device=self.car.device) + .5) / K
            at = (u * G).long().clamp_max(G - 1)                                 # nearest sample of the exposure
            h = _hats(n, u).view(n, m, sub)                                      # [n, cell, sub]
            out = torch.empty((P, m * m, n * n), dtype=torch.float32, device=self.car.device)
            for p0 in range(0, P, 16):
                sl = slice(p0, p0 + 16)
                w = self._weight[sl][:, at][:, :, at].view(-1, m, sub, m, sub)
                plain = self._plain()[sl][:, at][:, :, at].view(-1, m, sub, m, sub)
                fold = lambda x: torch.einsum("ima,jnb,pmanb->pmnij", h, h, x)
                top, total = fold(w), w.sum((2, 4))
                top_p, total_p = fold(plain), plain.sum((2, 4))
                mean = torch.where((total > 0)[..., None, None], top / total.clamp_min(1e-300)[..., None, None],
                                   torch.where((total_p > 0)[..., None, None], top_p / total_p.clamp_min(1e-300)[..., None, None],
                                               (h.mean(2).T[:, None, :, None] * h.mean(2).T[None, :, None, :])[None]))
                out[sl] = mean.reshape(-1, m * m, n * n).float()
            self._cache[key] = out
        return self._cache[key]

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
        key = ("operator", s_in, s_out)
        if key in self._cache:
            return self._cache[key]
        S, dev, n = s_out, self.car.device, len(self.partial)
        share = self.pushed(s_in, s_out)                                         # [n, S * S]
        axis = torch.full((S,), 1 / (S - 1), dtype=DT, device=dev)
        axis[0] *= .5
        axis[-1] *= .5
        volume = (axis[:, None] * axis[None, :]).reshape(-1)
        live = share >= self.floor
        num = torch.eye(S * S, dtype=DT, device=dev)[None] * live[:, :, None]   # [n, node, source node]
        den = share * volume[None] * live
        inside = torch.ones((3, S), dtype=torch.bool, device=dev)               # a shift by -1, 0, 1 that stays inside
        inside[0, 0] = False
        inside[2, -1] = False
        for _ in range(2 * S):                                                   # grow from the nodes that have a share
            empty = den <= 0
            if not bool(empty.any()):
                break
            n2, d2 = num.view(n, S, S, S * S), den.view(n, S, S)
            pn, pd = torch.zeros_like(n2), torch.zeros_like(d2)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a or b:
                        ok = inside[a + 1][:, None] & inside[b + 1][None, :]     # node (i, j) has a neighbour (i + a, j + b)
                        pn += torch.roll(n2, (-a, -b), (1, 2)) * ok[None, :, :, None]
                        pd += torch.roll(d2, (-a, -b), (1, 2)) * ok[None]
            num = torch.where(empty[:, :, None], pn.view_as(num), num)
            den = torch.where(empty, pd.view_as(den), den)
        M = torch.where((den > 0)[:, :, None], num / den.clamp_min(1e-300)[:, :, None], torch.zeros_like(num)) * volume[None, :, None]
        self._cache[key] = M.float()
        return self._cache[key]
