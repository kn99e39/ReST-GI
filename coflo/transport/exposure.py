"""Exposure of the carrier's surfaces: the part of a patch that another surface lies on.

Where an object rests on a surface (a box on a floor, a gap far narrower than the node spacing), no light reaches the
part of the surface under it. The irradiance therefore steps to zero along the object's outline, inside a patch, and
a state's spatial hats cannot hold a step: a node whose hat is half under the object holds the flux of the exposed
half, and its lumped value (the flux over the whole hat) is half the irradiance beside the object. Read at the first
hit that is a dark band of one node spacing around every resting object; in the link coupling the same value is the
sender's radiance, so the surface beside the object also sends too little (WL146E, cushion room: floor within 8
pixels of the cube 3.6 % of the image mean too dark).

The exposure e(y) of a surface point is 0 (covered) or 1. A point is covered where the segment that rises from it along
the normal, from LIFT to LIFT + ``reach`` times the square root of the patch area, meets another shape or starts inside one:
- a gap under an object. The reach is 0.18 of the spacing of the 7 nodes of an incident state at the default. Under a
  plane that rises at the angle b from the point the irradiance is (1 - cos b) / 2 of the open one, so what this leaves out
  is dark where the cover is flat (a box 1 cm over a floor: 7 % at 1.7 cm under its edge) and small where it is steep; or
- an object that stands on the surface without a gap (spheres and boxes; the inside of a mesh is not known).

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

Which points are covered. ``ShapeCover`` asks the shapes, in kernels (exposure.cu): the carrier's surfaces and the emitting ones,
in closed form, meshes by the ray tracing units. A rigid edit leaves the covered points of a patch as they were unless a
shape that has not moved with the patch was near it or is near it now, so ``update`` asks only such patches. What is made from
a cover (the shares above, the tables of the coupling, the links on the patch) is made again only for patches whose covered points
are others than before: ``stamp`` numbers for every patch the state (``version``) since which its cover is what it is.
``SceneCover`` asks a ray test of the scene, on tensors: for scenes with shapes that are neither, and as the reference of the
tests. ``scene_exposure`` takes the one that fits a scene.

The traced coupling (coflo.transport.coupling.couple) does not use the exposure.
"""

from pathlib import Path

import numpy as np
import torch

from ..geometry.surfaces import _stretch
from ..physical.cuda_kernel import Program, on_host, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.shapes import KINDS, Shapes
from .links import rest_frames, rest_planes, rest_poses

DT = torch.float64
LIFT = 1e-3                             # x sqrt(patch area): how far above the surface what covers it is asked for
LANES = 1 << 23                         # points of a kernel pass
KEPT = 1 << 29                          # bytes of the points on meshes that are kept for a grid


def scene_exposure(adapter, carrier, **settings):
    """The Exposure of a carrier in an adapter's scene. The shapes of the scene that are no surfaces of the carrier are its emitting surfaces
    (adapter.emitters; ``others`` in their order). Where it holds others besides, the scene's ray test is asked."""
    lights = [s for s, _ in getattr(adapter, "emitters", ())]
    known = {s.shape_id for s in (*carrier.specs, *lights)}
    cover = None
    if any(s.kind == "mesh" for s in lights) or any(shape.id() not in known for shape in adapter.scene.shapes()):
        from ..physical.tracing import surface_cover
        cover = surface_cover(adapter)
    return Exposure(carrier, cover, others=[(s.kind, s.to_world) for s in lights], **settings)


class ShapeCover:
    """The covered points of the patches, from the shapes themselves (see the module text)."""

    def __init__(self, carrier, others, reach):
        car = self.car = carrier
        dev, NP, kinds = car.device, car.NP, [s.kind for s in car.specs]
        self.program = Program(Path(__file__).with_suffix(".cu"))
        shapes = [(kind, i) for i, kind in enumerate(kinds)] + [(kind, -1 - k) for k, (kind, _) in enumerate(others)]
        self.shapes = Shapes(self.program, car, shapes, [self._inverse(pose) for _, pose in others])
        self.cover = ray_kernel(self.program, "cover") if self.shapes.meshes else self.program.cover
        # the patches in the rest frames of their surfaces (Charts)
        on = lambda *some: torch.nonzero(torch.tensor([k in some for k in kinds], device=dev)[car.patch_surface])[:, 0]
        flat, bent = on("rect", "box"), on("sphere")
        chart = torch.zeros((NP, 12), dtype=DT, device=dev)
        if len(flat):
            chart[flat] = rest_planes(car, flat)[:, :4].reshape(-1, 12)
        if len(bent):
            of = lambda x: torch.tensor(x, dtype=DT, device=dev)[car.patch_face[bent]]
            nu, nv, k = of([f[5] for f in car._faces]), of([f[6] for f in car._faces]), bent - of(car.face_base[:-1])
            chart[bent, :4] = torch.stack((k % nu / nu, 1 / nu, torch.floor(k / nu) / nv, 1 / nv), 1)
        onto = [_stretch(s.to_world)[:3, :3] if s.kind == "sphere" else torch.eye(3, dtype=DT) for s in car.specs]
        size, n = torch.sqrt(car.patch_area), 9
        c = torch.arange(n, dtype=DT, device=dev) / (n - 1)
        x = rest_frames(car, torch.arange(NP, device=dev).repeat_interleave(n * n), c.repeat_interleave(n).repeat(NP), c.repeat(n * NP))[0].view(NP, n * n, 3)
        centre = (x.amin(1) + x.amax(1)) / 2
        radius = 1.05 * (x - centre[:, None]).norm(dim=-1).amax(1) + (LIFT + reach) * size + 1e-5
        real = lambda x: x.to(torch.float32).contiguous()
        self.charts = self.program.struct("Charts", surface=car.patch_surface.to(torch.int32), kind=upload([KINDS.index(k) for k in kinds], torch.int32), chart=real(chart),
                                          stretch=upload(torch.stack([torch.stack((m, torch.linalg.inv(m).T)) for m in onto]), torch.float32), row=None, points=None,
                                          ball=real(torch.cat((centre, radius[:, None]), 1)), size=real(size), lift=LIFT, reach=reach)
        self.unmoved = self.program.struct("Moves", body=None, by=None, before=None)
        self._on_mesh = np.array([k == "mesh" for k in kinds])[on_host(car.patch_surface)]     # of every patch, on the host
        self._kept = {}

    @staticmethod
    def _inverse(pose):
        return torch.linalg.inv(torch.as_tensor(pose, dtype=DT).reshape(4, 4).cpu())

    def place(self, k, pose):
        self.shapes.place(k, self._inverse(pose))

    def asked(self):
        """The patches whose covered points can be others than at the last call; at the first call those that can have any."""
        moves = self.shapes.follow()
        if moves is not None and not moves:
            return np.zeros(0, np.int64)
        self.charts.set(pose=rest_poses(self.car).contiguous())
        near = torch.empty(self.car.NP, dtype=torch.bool, device=self.car.device)
        self.program.ask(len(near), self.charts, self.shapes.given, self.unmoved if moves is None else moves.given, near)
        return np.flatnonzero(near.cpu().numpy())

    def _on_meshes(self, G, patches):
        """What the kernel cannot compute: the grid's points and normals on patches of meshes, in the rest frames, as (row of every patch, [rows,
        G * G, 2, 3])."""
        car, dev, n = self.car, self.car.device, G * G
        c = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        out = torch.empty((len(patches), n, 2, 3), dtype=torch.float32, device=dev)
        for k in torch.arange(len(patches), device=dev).split(256):
            x, up, _ = rest_frames(car, patches[k].repeat_interleave(n), c.repeat_interleave(G).repeat(len(k)), c.repeat(G * len(k)))
            out[k] = torch.stack((x, up), 1).view(len(k), n, 2, 3).float()
        row = torch.full((car.NP,), -1, dtype=torch.int32, device=dev)
        row[patches] = torch.arange(len(patches), dtype=torch.int32, device=dev)
        return row, out

    def _points(self, G, some):
        """_on_meshes for the patches of meshes among ``some`` (their numbers, on the host). The points stand in the rest frames, which no pose changes: what was
        computed for a patch is kept (up to KEPT bytes a grid), so that an update asks the charts only for patches it has not met before. Which patches have their
        points is known on the host: an update that meets no new one waits for nothing here."""
        dev = self.car.device
        if G not in self._kept:
            self._kept[G] = [torch.full((self.car.NP,), -1, dtype=torch.int32, device=dev), torch.empty((0, G * G, 2, 3), dtype=torch.float32, device=dev), np.zeros(self.car.NP, bool)]
        row, points, have = self._kept[G]
        wanted = some[self._on_mesh[some]]
        new = wanted[~have[wanted]]
        if not len(new):
            return row, points
        if (len(points) + len(new)) * G * G * 24 > KEPT:
            return self._on_meshes(G, upload(wanted, torch.int64))
        at = upload(new, torch.int64)
        row[at] = torch.arange(len(points), len(points) + len(new), dtype=torch.int32, device=dev)
        have[new] = True
        self._kept[G][1] = torch.cat((points, self._on_meshes(G, at)[1]))
        return row, self._kept[G][1]

    def sample(self, patches, G, known=None):
        """The covered points of a G x G grid of cell midpoints (u index first) on each of these patches: ([n, G * G] bool on the device, their numbers, and
        whether they are others than in ``known``, an exposure's (code, e))."""
        patches = np.asarray(patches, np.int64)
        n, step, dev = len(patches), max(1, LANES // (G * G)), self.car.device
        found = torch.empty((n, G * G), dtype=torch.bool, device=dev)
        told = torch.zeros((2, n), dtype=torch.int32, device=dev)
        code, exposed = known or (None, None)
        which = upload(patches, torch.int32)
        for k in range(0, n, step):
            some = which[k:k + step]
            row, points = self._points(G, patches[k:k + step])
            self.cover(len(some) * G * G, self.charts.set(row=row, points=points), self.shapes.given, some, G, found[k:], told[0, k:], code, exposed, told[1, k:])
        self.charts.set(row=None, points=None)
        count, other = told.cpu().numpy()
        return found, count, other > 0


class SceneCover:
    """The covered points of the patches by cover(point [N, 3], direction [N, 3], reach [N]) -> bool [N], a ray test of the scene
    (coflo.physical.tracing.surface_cover), on tensors. Whatever the scene holds can cover, so what an edit leaves as it was is not known: all
    patches are asked again."""

    def __init__(self, carrier, cover, reach):
        self.car, self.cover, self.reach = carrier, cover, reach

    def place(self, k, pose):
        """(The scene knows where its shapes are.)"""

    def asked(self):
        return np.arange(self.car.NP)

    def sample(self, patches, G, known=None):
        car, dev = self.car, self.car.device
        which = torch.as_tensor(patches, device=dev)
        c = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        q = torch.stack((c.repeat_interleave(G), c.repeat(G), torch.full((G * G,), .5, dtype=DT, device=dev), torch.full((G * G,), .5, dtype=DT, device=dev)), -1)
        found = torch.empty((len(which), G * G), dtype=torch.bool, device=dev)
        solids = [(i, car._matrices[i][1]) for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]
        for k in torch.arange(len(which), device=dev).split(max(1, (1 << 21) // (G * G))):
            p = which[k].repeat_interleave(G * G)
            x, n, _ = car.rays(p, torch.zeros_like(p), q.repeat(len(k), 1))
            size = torch.sqrt(car.patch_area[p])
            x = x + n * (LIFT * size)[:, None]
            hit = self.cover(x, n, self.reach * size)
            for i, inverse in solids:                                            # an object that stands on the surface
                y = x @ inverse[:3, :3].T + inverse[:3, 3]
                inside = (y.norm(dim=-1) < 1) if car.specs[i].kind == "sphere" else (y.abs() < 1).all(-1)
                hit |= inside & (car.patch_surface[p] != i)
            found[k] = hit.view(-1, G * G)
        other = torch.zeros(len(which), dtype=torch.bool, device=dev)
        if known is not None:
            code, exposed = known[0][which], known[1]
            before, on = (code == -2)[:, None].repeat(1, G * G), code >= 0
            before[on] = ~exposed[code[on].long()].flatten(1)
            other = (found != before).any(1)
        return found, found.sum(1).cpu().numpy(), other.cpu().numpy()


def _hats(size, u):
    """[size, n]: hat functions of a lattice axis with ``size`` nodes at the points u."""
    index = torch.arange(size, dtype=DT, device=u.device)
    return (1 - (u[None, :] * (size - 1) - index[:, None]).abs()).clamp_min(0)


class Exposure:
    """Exposure of every patch of a carrier at its current poses (see the module text).

    partial: the patches with a covered and an exposed part, in order; e [partial, grid (u), grid (v)] bool: their exposed points.
    code [NP] (int32): the row of a patch in ``e``, -1 without a covered part, -2 when it is covered entirely (hidden)."""

    def __init__(self, carrier, cover=None, grid=48, reach=0.03, floor=0.15, skip=None, scout=12, others=()):
        """cover: None (ShapeCover: the carrier's surfaces and ``others``, (kind, pose) of shapes besides them, cover its patches) or the ray
        test of a SceneCover. grid: samples a side of a patch. scout: the grid that is asked first on a carrier with more than LANES points
        on the full one; only patches with a covered point on it are then sampled (a covered part smaller than a scout cell is missed).
        skip: patches that are left as fully exposed (a bool [NP] mask)."""
        car = self.car = carrier
        NP, G, dev = car.NP, int(grid), car.device
        self.grid, self.reach, self.floor = G, float(reach), float(floor)
        self.sampler = ShapeCover(car, others, self.reach) if cover is None else SceneCover(car, cover, self.reach)
        self.scout = int(scout) if 0 < scout < G and NP * G * G > LANES else 0
        self.skip = None if skip is None else skip.cpu().numpy()
        self.revision, self.version = None, 0                                   # version: counts the states of the cover
        self._count, self._row, self._since = (np.full(NP, k, np.int32) for k in (0, -1, 0))    # covered points, row in ``e``, version
        self.partial, self.e = torch.zeros(0, dtype=torch.long, device=dev), torch.zeros((0, G, G), dtype=torch.bool, device=dev)
        self._cache, self._earlier = {}, {}
        self._rest = {}                                                         # what belongs to grid, lattices and charts
        self._middles = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        self._density = None                                                    # [NP, G]: a chart's density at the grid's columns
        if not getattr(car, "uniform_measure", True):
            q = torch.full((NP * G, 4), .5, dtype=DT, device=dev)
            q[:, 0] = self._middles.repeat(NP)
            self._density = car.chart_density(torch.arange(NP, device=dev).repeat_interleave(G), q).view(NP, G).clamp_min(0)
        self.update()

    def place(self, k, pose):
        """Another pose of the k-th shape of ``others``; the next update() applies it."""
        self.sampler.place(k, pose)
        self.revision = None

    def update(self):
        """Bring the exposure to the carrier's current poses. Returns whether the covered points of any patch are others than before."""
        G, first = self.grid, not self.version
        if self.revision == self.car.pose_revision:
            return False
        self.revision = self.car.pose_revision
        asked = self.sampler.asked()
        if self.skip is not None:
            asked = asked[~self.skip[asked]]
        patches = asked[self.sampler.sample(asked, self.scout)[1] > 0] if self.scout else asked
        found, covered, other = self.sampler.sample(patches, G, None if first else (self.code, self.e))
        count = self._count.copy()
        count[asked] = 0
        count[patches] = covered
        changed = count != self._count
        changed[patches] |= other
        if not first and not changed.any():
            return False
        self.version += 1
        partial = np.flatnonzero((count > 0) & (count < G * G))
        fresh = changed[partial]                                                # the others keep their points, and what is made from them
        source = np.where(fresh, len(self.partial) + np.cumsum(fresh) - 1, self._row[partial])
        self._count, self._row = count, np.full_like(self._row, -1)
        self._row[partial] = np.arange(len(partial))
        self._since[changed] = self.version
        self.row, self.code, self.stamp, self._covered = upload(np.stack((self._row, np.where(count == G * G, -2, self._row), self._since, count)), torch.int32)
        self.partial, self._source, self._fresh = (upload(x, torch.int64) for x in (partial, source, np.flatnonzero(fresh)))
        e = ~found[upload(np.searchsorted(patches, partial[fresh]), torch.int64)].view(-1, G, G)
        self.e = torch.cat((self.e, e))[self._source]
        self._earlier, self._cache = self._cache, {}
        return True

    @property
    def rows(self):
        """``row`` on the host: the row of every patch in ``e``, -1 for one that has none."""
        return self._row

    @property
    def counts(self):
        """[NP] on the host: the covered points of every patch."""
        return self._count

    @property
    def exposed(self):
        """[NP]: exposed share of the patch's chart."""
        return 1 - self._covered.to(DT) / self.grid ** 2

    @property
    def involved(self):
        """[NP] bool: patches with any covered point."""
        return self._covered > 0

    @property
    def hidden(self):
        """The patches that are covered entirely."""
        return torch.nonzero(self.code == -2)[:, 0]

    def _made(self, key, make):
        """make(rows) for all patches with a covered part, kept until the next update and, for the patches whose cover is
        then the same, beyond it."""
        if key not in self._cache:
            old = self._earlier.get(key)
            if old is None:
                out = make(torch.arange(len(self.partial), device=self.car.device))
            else:
                out = (torch.cat((old, make(self._fresh))) if len(self._fresh) else old)[self._source]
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

    def _volumes(self, n, rows):
        """(exposed, whole) hat volumes of the n x n nodes of these partial patches, [rows, n * n] each (whole: one row for
        all on uniform charts)."""
        def rest():
            h = _hats(n, self._middles)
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
        code = torch.where(patch < NP, self.code[patch.clamp_max(NP - 1)].long(), -1)
        out = code == -2
        if len(self.partial):
            iu, iv = ((x * G).long().clamp(0, G - 1) for x in (u, v))
            out = out | ((code >= 0) & ~self.e[code.clamp_min(0), iu, iv])
        return out

    def normalise(self, values, s_in, s_out, patches=None, keep=None):
        """In place on the moments of an outgoing (s_out) state that is a response to an incident (s_in) state:
        values [rows, NB, s_out^2, NA, 3] for all carrier patches, or for ``patches`` (one row each). Every node's
        moment is divided by its pushed share; a node whose share is under ``floor`` takes the mean radiance of the
        nodes around it that have more, weighted by their exposed volumes. keep: a bool [NP] mask of the patches this
        applies to (default: all). Returns values."""
        if not len(self.partial):
            return values
        r = self._row if keep is None else np.where(on_host(keep), self._row, -1)
        r = r if patches is None else r[on_host(patches)]
        at = np.flatnonzero(r >= 0)
        if not len(at):
            return values
        M = self.operator(s_in, s_out)
        for k, row in zip(upload(at, torch.long).split(64), upload(r[at], torch.long).split(64)):
            values[k] = torch.einsum("pjk,pbkax->pbjax", M[row], values[k].to(M.dtype)).to(values.dtype)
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
