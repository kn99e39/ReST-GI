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
- an object that stands on the surface without a gap: a sphere or a box that holds the point; a mesh, where a scene for kernels (coflo.physical.scene_kernel) answers the rays: everything that is met
  along the normal and in sixteen directions around it, within twice the square root of the patch area, is met from within (exposure.cu, enclosed). Skirting boards, shelves and picture frames on a wall
  are such things: closed or nearly so, with their front further away than the reach. A room is one as well, and the wall behind a sofa is near: so a thing covers only what lies in its box, and nothing of a
  surface that stands in its box altogether. Along a slab the way out can be long (a pillar whose foot reaches some centimetres into the slab of the floor): there a closed mesh covers what it meets from within on both
  sides, at right angles to the normal, within the same length (exposure.cu, sunk).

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
tests. ``scene_exposure`` takes the one that fits a scene: with a scene for kernels, which knows every shape, always the first.

The traced coupling (coflo.transport.coupling.couple) does not use the exposure.
"""

from pathlib import Path

import numpy as np
import torch

from ..geometry.surfaces import _stretch
from ..physical.cuda_kernel import GROUP, Program, Told, on_host, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.shapes import KINDS, Shapes
from .links import rest_frames, rest_planes, rest_poses, rest_poses_on_host

DT = torch.float64
LIFT = 1e-3                             # x sqrt(patch area): how far above the surface what covers it is asked for
LANES = 1 << 23                         # points of a kernel pass
KEPT = 1 << 29                          # bytes of the points on meshes that are kept for a grid


def _box(shape):
    """[4, 4]: the box [-1, 1]^3 around a shape of Mitsuba's scene, where it stands."""
    box = shape.bbox()
    low, high = (torch.tensor([float(x[k]) for k in range(3)], dtype=DT) for x in (box.min, box.max))
    pose = torch.diag(torch.cat(((high - low) / 2 + 1e-4, torch.ones(1, dtype=DT))))
    pose[:3, 3] = (low + high) / 2
    return pose


def scene_exposure(adapter, carrier, scene=None, **settings):
    """The Exposure of a carrier in an adapter's scene. The shapes of the scene that are no surfaces of the carrier are its emitting surfaces
    (adapter.emitters; ``others`` in their order). Where it holds others besides, the scene's ray test is asked; or ``scene``, the KernelScene of these shapes, whose rays meet all of them: it has to know of the others
    where they stand alone, so that the patches beside them are asked."""
    lights = [s for s, _ in getattr(adapter, "emitters", ())]
    known = {s.shape_id for s in (*carrier.specs, *lights)}
    cover = None
    if scene is not None and any(s.kind == "mesh" for s in carrier.specs):
        there = {shape.id(): shape for shape in adapter.scene.shapes()}
        others = [("mesh", _box(there[s.shape_id])) if s.kind == "mesh" else (s.kind, s.to_world) for s in lights] + [("mesh", _box(shape)) for name, shape in there.items() if name not in known]
        out = Exposure(carrier, None, others=others, scene=scene, **settings)
        return out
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
        self.scene = None                       # a coflo.physical.scene_kernel.KernelScene of this carrier, which has the meshes at their places already (take), or None
        self.bodies = self.program.struct("Bodies", owner=None, side=None, place=None, closed=None)
        self._on_mesh = np.array([k == "mesh" for k in kinds])[on_host(car.patch_surface)]     # of every patch, on the host
        self._kept, self._near, self._told = {}, None, None

    def take(self, scene):
        """From now on the rays ask this KernelScene (None: structures of this cover's own, which it places after every edit). Its shapes are those that this cover knows (scene_exposure)."""
        self.scene, self.shapes.others = scene, None if scene is None else (lambda: scene.handle)
        if scene is None:
            self.bodies = self.program.struct("Bodies", owner=None, side=None, place=None, closed=None)
            return
        surfaces = {s.shape_id: i for i, s in enumerate(self.car.specs)}                # (the first of ``shapes`` are the carrier's surfaces, in their order)
        self.bodies = self.program.struct("Bodies", owner=scene.parts.members["owner"], side=scene.sides, closed=scene.closed, place=upload([surfaces.get(name, -1) for name in scene.shape_ids], torch.int32))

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
        self.charts.set(pose=upload(rest_poses_on_host(self.car), DT))
        near = torch.empty(self.car.NP, dtype=torch.bool, device=self.car.device)
        self.program.ask(len(near), self.charts, self.shapes.given, self.unmoved if moves is None else moves.given, near)
        self._near = Told(near, self._near)
        return np.flatnonzero(self._near.numbers())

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

    def sample(self, patches, G, known=None, meanwhile=None):
        """The covered points of a G x G grid of cell midpoints (u index first) on each of these patches: ([n, G * G] bool on the device, their numbers, and
        whether they are others than in ``known``, an exposure's (code, e)). meanwhile: a function to call when all is sent off, before the host waits for the answer."""
        patches = np.asarray(patches, np.int64)
        n, step, dev = len(patches), max(1, LANES // (G * G)), self.car.device
        found = torch.empty((n, G * G), dtype=torch.bool, device=dev)
        told = torch.zeros((2, n), dtype=torch.int32, device=dev)
        code, exposed = known or (None, None)
        which = upload(patches, torch.int32)
        for k in range(0, n, step):
            some = which[k:k + step]
            row, points = self._points(G, patches[k:k + step])
            self.cover(len(some) * G * G, self.charts.set(row=row, points=points), self.shapes.given, some, G, found[k:], told[0, k:], code, exposed, told[1, k:], self.bodies)
        self.charts.set(row=None, points=None)
        self._told = Told(told, self._told)
        if meanwhile is not None:
            meanwhile()
        count, other = self._told.numbers()
        return found, count.copy(), other > 0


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

    def __init__(self, carrier, cover=None, grid=48, reach=0.03, floor=0.15, skip=None, scout=12, others=(), scene=None):
        """cover: None (ShapeCover: the carrier's surfaces and ``others``, (kind, pose) of shapes besides them, cover its patches) or the ray
        test of a SceneCover. scene: the KernelScene that a ShapeCover asks (ShapeCover.take). grid: samples a side of a patch. scout: the grid that is asked first on a carrier with more than LANES points
        on the full one; only patches with a covered and an exposed point on it are then sampled (a part smaller than a scout cell is missed).
        skip: patches that are left as fully exposed (a bool [NP] mask)."""
        car = self.car = carrier
        NP, G, dev = car.NP, int(grid), car.device
        self.grid, self.reach, self.floor = G, float(reach), float(floor)
        self.sampler = ShapeCover(car, others, self.reach) if cover is None else SceneCover(car, cover, self.reach)
        if scene is not None:
            self.sampler.take(scene)
        self.scout = int(scout) if 0 < scout < G and NP * G * G > LANES else 0
        self.skip = None if skip is None else skip.cpu().numpy()
        self.revision, self.version, self._aside = None, 0, None                # version: counts the states of the cover; _aside: see update
        self._count, self._row, self._since = (np.full(NP, k, np.int32) for k in (0, -1, 0))    # covered points, row in ``e``, version
        self.partial, self.e = torch.zeros(0, dtype=torch.long, device=dev), torch.zeros((0, G, G), dtype=torch.bool, device=dev)
        self._partial32 = self.partial.to(torch.int32)
        self._cache, self._earlier = {}, {}
        self._rest = {}                                                         # what belongs to grid, lattices and charts
        self._middles = (torch.arange(G, dtype=DT, device=dev) + .5) / G
        self._density = self._density32 = None                                  # [NP, G]: a chart's density at the grid's columns
        self.program = Program(Path(__file__).with_suffix(".cu"))
        if not getattr(car, "uniform_measure", True):
            q = torch.full((NP * G, 4), .5, dtype=DT, device=dev)
            q[:, 0] = self._middles.repeat(NP)
            self._density = car.chart_density(torch.arange(NP, device=dev).repeat_interleave(G), q).view(NP, G).clamp_min(0)
        self.update()

    def place(self, k, pose):
        """Another pose of the k-th shape of ``others``; the next update() applies it."""
        self.sampler.place(k, pose)
        self.revision = None

    def update(self, meanwhile=None):
        """Bring the exposure to the carrier's current poses. Returns whether the covered points of any patch are others than before. meanwhile: a function that sends off work that needs nothing of this; it is called once, when all rays
        of this update are on their way and the host would wait for what they find.

        The host has to know which patches are covered, and waits for the device twice. That is asked by a stream of its own, so that the answers do not wait for all that the device was told before: it
        goes on with that in the meantime."""
        waiting = [] if meanwhile is None else [meanwhile]
        if self.revision == self.car.pose_revision:
            for f in waiting:
                f()
            return False
        scene = getattr(self.sampler, "scene", None)
        if scene is not None:
            scene.follow()
        if torch.device(self.car.device).type != "cuda" or not isinstance(self.sampler, ShapeCover):
            changed = self._update()
            for f in waiting:
                f()
            return changed
        main = torch.cuda.current_stream()

        def others():
            if waiting:
                with torch.cuda.stream(main):
                    waiting.pop()()
        if self._aside is None:
            self._aside = torch.cuda.Stream(priority=-1)                        # (the host waits for it: no line goes before)
            main.synchronize()                                                  # (all that this object was made of is there)
        if scene is not None:
            scene.placed.wait(self._aside)
        with torch.cuda.stream(self._aside):
            changed = self._update(meanwhile=others)
        others()
        main.wait_stream(self._aside)
        for x in (self.row, self.code, self.stamp, self._covered, self.partial, self._source, self._fresh, self._partial32, self.e):
            x.record_stream(main)                                               # (their memory is not given to anybody of the other stream while this one may still read it)
        return changed

    def _update(self, **settings):
        G, first = self.grid, not self.version
        self.revision = self.car.pose_revision
        asked = self.sampler.asked()
        if self.skip is not None:
            asked = asked[~self.skip[asked]]
        patches, count = asked, self._count.copy()
        count[asked] = 0
        if self.scout:
            some = self.sampler.sample(asked, self.scout)[1]
            count[asked[some == self.scout ** 2]] = G * G
            patches = asked[(some > 0) & (some < self.scout ** 2)]
        found, covered, other = self.sampler.sample(patches, G, None if first else (self.code, self.e), **settings)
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
        self._partial32 = self.partial.to(torch.int32)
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

    def _grid_of(self):
        """The kernels' Grid: the exposed points of the patches with a covered part."""
        if self._density is not None and self._density32 is None:
            self._density32 = self._density.float().contiguous()
        return self.program.struct("Grid", e=self.e, patch=self._partial32, density=self._density32, G=self.grid)

    def spread(self, levels, n, first=0):
        """[partial, n * n, cells] (float32): mean of every hat over the exposed part of each cell of a patch, for the cells of the levels from ``first`` up to ``levels``, not included, level after
        level (cells in (i, j) order, i along u), under the chart's area density; a cell without exposed area takes the mean over the whole cell. The numbers of a cell sum to one."""
        def make(rows):
            cells = sum(1 << 2 * l for l in range(first, levels))
            out = torch.empty((len(rows), n * n, cells), dtype=torch.float32, device=self.car.device)
            self.program.spread(out.numel(), self._grid_of(), rows.to(torch.int32), first, cells, n, out)
            return out
        return self._made(("spread", first, levels, n), make)

    def cell_means(self, level, n):
        """[partial, 4^level, n * n]: spread() of one level, cell by cell."""
        return self.spread(level + 1, n, level).mT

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
        return self.normalise_all([(values, patches)], s_in, s_out, keep)[0]

    def normalise_all(self, parts, s_in, s_out, keep=None):
        """normalise() of several values, [(values, patches), ..], whose lists of patches go to the device together."""
        if not len(self.partial):
            return [values for values, _ in parts]
        row = self._row if keep is None else np.where(on_host(keep), self._row, -1)
        rows = [row if patches is None else row[on_host(patches)] for _, patches in parts]
        ats = [np.flatnonzero(r >= 0) for r in rows]
        if not any(len(at) for at in ats):
            return [values for values, _ in parts]
        jobs, M, N, first = upload(np.concatenate([np.stack((at, r[at]), 1) for at, r in zip(ats, rows)]), torch.int32), self.operator(s_in, s_out), s_out ** 2, 0
        for (values, _), r, at in zip(parts, rows, ats):
            mine, first = jobs[first:first + len(at)], first + len(at)
            if not len(at):
                continue
            if values.dtype == torch.float32 and values.is_contiguous() and values.shape[3] == 1:
                out = torch.empty((len(at), values.shape[1], N, 3), dtype=torch.float32, device=values.device)
                self.program.normalised(out.numel() // 3, mine, M, values.shape[1], N, values, out)
                self.program.put_back(out.numel(), mine, values.shape[1] * N * 3, out, values)
            else:
                self._normalise(values, r, at, M)
        return [values for values, _ in parts]

    def _normalise(self, values, r, at, M):
        for k, row in zip(upload(at, torch.long).split(64), upload(r[at], torch.long).split(64)):
            values[k] = torch.einsum("pjk,pbkax->pbjax", M[row], values[k].to(M.dtype)).to(values.dtype)
        return values

    def operator(self, s_in, s_out):
        """[partial, s_out^2, s_out^2] (float32): ``normalise`` as a matrix on the spatial nodes of a patch: every node's moment over its pushed share; a node whose share is under ``floor`` takes the
        nodes around it, which grow from those that have more, by their exposed volumes."""
        def make(rows):
            from .material_readout import plain_weights
            plain = self._once(("plain32", s_in, s_out), lambda: plain_weights(s_in, s_out, self.car.device, DT).float().contiguous())
            out = torch.empty((len(rows), s_out ** 2, s_out ** 2), dtype=torch.float32, device=self.car.device)
            self.program.operators(len(rows) * GROUP, self._grid_of(), rows.to(torch.int32), plain, s_in, s_out, self.floor, out)
            return out
        return self._made(("operator", s_in, s_out), make)
