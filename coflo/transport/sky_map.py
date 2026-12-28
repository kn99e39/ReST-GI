"""The sky's light on the patches, read by the camera in place of a light sample a pixel.

A build asks the light of the environment anyway: at the points of every patch, for the source state (coflo.transport.direct_source). What the points say of the sky (the
environment without its brightest spots, coflo.physical.sky_light) is kept here as a map of every patch, and the camera reads the irradiance at its first hit from it. A pixel
then has no noise from the sky, and its one light sample is left to the sun, for the sharp shadows. The camera owns the same light as before (every path of one scattering,
coflo.rendering.first_hit); it takes this part of it from more points than the pixel's own.

    light = SkyLight(kernel_scene)
    points.sky = SkyMap(points, light)          # points: a DirectSource on that kernel scene. Its add() asks the light in two parts from then on and leaves the maps here
    map = points.sky.given(program)             # the kernels' ``SkyMap`` (sky_map.cuh: sky_on), of the last build

Where the rays go. Indoors a point sees a few hundredths of the sky, through a window. So the first build asks for every patch how much light each field of the
environment sends it (``look``: some rays from random points of the patch into every field), and from then on the directions are drawn by these shares. A small part of what
a field would send with nothing in the way (``open``) is added to its share, so that no direction is ever left out: what an object uncovers later is found, with
more noise, and the mean is right whatever the shares are. The patches of a surface that has moved are asked again at every build.

The smoothing. A patch has ``side`` x ``side`` points with one ray each or a few. What they say is put together from three layers, each taken only as far as it stands out
of its own noise (the factor 1 - (far sigma)^2 / square, squares and variances averaged over the neighbours): a plane over the patch; what 7 x 7 nodes have beside the plane; and
what 12 x 12 blocks have beside the nodes, for the edges where a wall or an object cuts the patch. The noise is measured on the rays themselves. The factors (FAR) and
the layers were chosen on the maps of the Dining Room against 256 rays a point (WL151): one ray a point is 7 % off in the median at the camera's read points, the nodes of a
state without this smoothing 11 %.

A patch in parts. A wall that stands on a patch, or an object that lies on it, cuts it: behind the wall it may be broad daylight, under the object it is night. The points of
one part make the map: the part with the most points that have nothing close above them. The others are left out of it, and a read point beside that part is told so (sky_map.cuh,
``holds``): the camera then asks the sky itself there, in directions drawn by the patch's shares. Which points hang together is asked by a short ray from every point to the next one, a
little above the surface: of all patches at the first build, then of those near a surface that has moved.

The patches that stand. One ray a point leaves blotches of some percent, and an edge between two patches where both are smoothed apart: the camera looks straight at them. So the light that the sky
sends past the shapes that stand is gathered over many builds, for the patches of these shapes (coflo.transport.standing_light), and their maps are

    what comes past the shapes that stand (many rays, kept)  -  what the moving shapes take of that (``less``: the rays of the build that a moving shape is in the way of, and nothing else)

Then ``divide`` has said which patches these are: they are looked at past the standing shapes alone, for the shares of the fields and for the part that has a map.

What the map does not hold. It has the irradiance and the mean cosine of the arrival, which is all that a diffuse response asks (that of a rough plastic's body
goes through its boundary at that cosine). The mirror-like part of a response takes the sky from the direction that the camera draws from the material.

Not exact, unlike a light sample: the light of the sky is smoothed over the patch as said, and the irradiance is that on the surface at the points, not on the normal that a pixel's shading may
have. Its mean over a patch is that of the rays.
"""

import numpy as np
import torch

from ..physical.cuda_kernel import upload
from ..physical.ray_kernel import ray_kernel
from ..physical.scene_kernel import ALL, STANDING

NODES, BLOCKS = 7, 12                                       # sky_map.cuh: SKY_NODES, SKY_BLOCKS
BOX, HELD, MEANS, IN_BLOCKS = 29, 20, 6, 5                   # direct_source.cu: BOX, HELD, and the numbers of ``means`` of a node and of a block
MOST_ROWS = 48                                              # .. MOST_ROWS
FAR = 1., 1., 2.                                            # standard deviations that count as noise: of the plane's slopes, at the nodes, in the blocks
LOOKS = 1 << 23                                             # rays of a launch of ``looking``


class SkyMap:
    def __init__(self, points, light, rays=1, fine=4, look=64, again=4, open=.02, suns=4):
        """points: a coflo.transport.direct_source.DirectSource with a kernel scene; light: the SkyLight of that scene. rays, fine: how many rays to the sky a point has on the patches that hold
        their flux alone (or whose light nobody reads by direction), and on the others. look, again: rays from a patch into a field of the sky, at first and after a move of its surface.
        open: see the module text. suns: how many directions towards the sun the camera draws at a read point (they cost a shadow ray each, no other camera ray)."""
        if points.scene is None or points.scene is not light.scene:
            raise ValueError("the points ask another scene than the one whose sky this is")
        if points.side % BLOCKS or points.side % (NODES - 1) or points.side > MOST_ROWS:
            raise ValueError(f"the cells of a patch must divide into {BLOCKS} blocks and {NODES - 1} intervals along an axis, and be {MOST_ROWS} at most")
        self.points, self.light, self.rays, self.fine, self.look, self.again, self.open, self.suns = points, light, int(rays), int(fine), int(look), int(again), float(open), int(suns)
        car, new = points.car, lambda *shape: torch.zeros(shape, dtype=torch.float32, device=points.car.device)
        self.P = P = int(car.NP)
        self.view, self.node, self.block, self.cosine = None, new(P, NODES ** 2, 3), new(P, BLOCKS ** 2, 3), new(P)
        self._taken = None
        self.apart, self.parted = (torch.zeros(shape, dtype=torch.uint8, device=car.device) for shape in ((P, points.cells), P))
        surface = car.patch_surface.cpu().numpy()
        self._on = [np.flatnonzero(surface == i) for i in range(len(car.specs))]    # the patches of every surface: as a range where they are one, which is read without a copy
        self._on = [slice(int(k[0]), int(k[-1]) + 1) if len(k) and k[-1] - k[0] == len(k) - 1 else k for k in self._on]
        self._rows = np.arange(P)
        self.revision, self._worlds, self._given, self._of = None, None, {}, {}
        self._any = (torch.arange(light.fields, dtype=torch.float64, device=car.device) + 1) / light.fields
        self._cut = torch.zeros((P, points.cells, 3), dtype=torch.uint8, device=car.device)     # what stood between the points of the patches when their parts were found last
        self.stands, self.within = None, None                                       # divide: the patches that stand ([NP] bool, on the host), and their parts (apart, parted) among the shapes that stand

    def divide(self, stands):
        """The patches ``stands`` ([NP] bool, on the host; None: none) are looked at past the shapes that stand alone from now on (see the module text)."""
        self.stands, self.within, self.view = stands, None, None

    # ------------------------------------------------------------------------------------------------ where the rays go, and which points hang together
    def aim(self):
        """Brings the shares of the fields and the parts of the patches to the present poses."""
        car = self.points.car
        worlds = [world for world, _ in car.world]
        if self.view is None:
            self.view = torch.empty((self.P, self.light.fields), dtype=torch.float32, device=car.device)
            self._boxes = self._rest = None
            self._of.clear()
            everything = torch.arange(self.P, dtype=torch.int32, device=car.device)
            if self.stands is None:
                self._look(everything, self.look)
            else:
                stand, move = (upload(np.flatnonzero(k), torch.int32) for k in (self.stands, ~self.stands))
                self._look(stand, self.look, STANDING)
                self._look(move, self.look)
                self.within = torch.zeros_like(self.apart), torch.zeros_like(self.parted)
                self._part(stand, STANDING, None, self.within)
            self._part(everything, ALL, self.within, anew=True)
        else:
            moved = tuple(i for i, (a, b) in enumerate(zip(self._worlds, worlds)) if a is not b and not torch.equal(a, b))
            if not moved:
                return
            if moved not in self._of:                                           # (the list is kept: to find it waits for the device)
                self._of[moved] = upload(np.sort(np.concatenate([self._rows[self._on[i]] for i in moved])), torch.int32)
            self._look(self._of[moved], self.again)
            self._part(upload(self._near(moved, worlds), torch.int32), ALL, self.within)
        self._worlds = worlds

    def _look(self, some, per, kinds=ALL):
        """The shares of the fields for these patches, by ``per`` rays into every field, past the shapes of these kinds."""
        run, scene, fields = self.points.program, self.points.scene, self.light.fields
        for part in some.split(max(1, LOOKS // (fields * per))) if len(some) else ():
            part, weight = part.contiguous(), torch.empty((len(part), fields), dtype=torch.float32, device=some.device)
            points = self.points.asked(part, 1)
            ray_kernel(run, "looking")(weight.numel(), scene.given(run), self.light.given(run), points, per, self.open, 20151, kinds, weight)
            sums = torch.cumsum(weight, 1, dtype=torch.float64)                 # the shares up to and with each field; a patch that looks at no light at all: any field will do
            total = sums[:, -1:]
            self.view[part.long()] = torch.where(total > 0, sums / total.clamp_min(1e-300), self._any).float()

    def _part(self, some, kinds=ALL, within=None, out=None, anew=False):
        """Which cells of these patches do not belong to the part that the map is made of (out: (apart, parted); default: the map's own). within: (apart, parted), a division that is there already.
        anew: also of patches that are cut as they were (the division within them is another one)."""
        run, scene, cells, two = self.points.program, self.points.scene, self.points.cells, lambda x: run.struct("Parts", **dict(zip(("apart", "parted"), x if x is not None else (None, None))))
        for part in some.split(max(1, LOOKS // (3 * cells))) if len(some) else ():
            part = part.contiguous()
            cut, points = torch.empty((len(part), cells, 3), dtype=torch.uint8, device=some.device), self.points.asked(part, 1)
            ray_kernel(run, "ways")(cut.numel(), scene.given(run), points, kinds, cut)
            same = None
            if out is None:                                                     # (most patches that something has come near are cut as they were: their parts are the same)
                same = torch.zeros(len(part), dtype=torch.uint8, device=some.device)
                run.other(cut.numel() // 4, points, cut, self._cut, int(anew), same)
            run.parts_of(len(part), points, cut, two(within), two((self.apart, self.parted) if out is None else out), same)

    def _near(self, moved, worlds):
        """The patches (on the host) whose boxes meet that of a moved surface on its way from where it stood to where it stands, and those of the moved surfaces."""
        if self._rest is None:                                                  # the boxes of the patches, middle and half size: in the rest frames of their surfaces, and in the world
            x = self.points.frames[:, :, :3]
            low, high = x.amin(1).double().cpu().numpy(), x.amax(1).double().cpu().numpy()
            self._rest, self._boxes = ((low + high) / 2, (high - low) / 2), np.empty((2, 3, self.P))             # (.. least and largest, axis by axis)
            for i, world in enumerate(self._worlds):
                self._place(i, world)
            self._reach = .1 * self._rest[1].max(1)                             # (what lies on a patch is a little above it)
        old = [self._around(i) for i in moved]
        for i in moved:
            self._place(i, worlds[i])
        low, high = self._boxes
        near = np.zeros(self.P, bool)
        for i, a in zip(moved, old):
            b = self._around(i)
            least, largest = np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
            here = low[0] - self._reach <= largest[0]
            for k in range(3):
                here &= high[k] + self._reach >= least[k]
                here &= low[k] - self._reach <= largest[k]
            near |= here
        return np.flatnonzero(near)

    def _around(self, i):
        on = self._boxes[:, :, self._on[i]]
        return on[0].min(1), on[1].max(1)

    def _place(self, i, world):
        on, m = self._on[i], self.points.pose_of(i, world)
        middle, half = m[:3, :3] @ self._rest[0][on].T + m[:3, 3:], np.abs(m[:3, :3]) @ self._rest[1][on].T
        self._boxes[0][:, on], self._boxes[1][:, on] = middle - half, middle + half

    # ------------------------------------------------------------------------------------------------ the maps
    def take(self, part, patches, suns, rays):
        """The maps of the patches (int32; None: all) from what the rays of a launch brought to their points (DirectSource.ask_apart: flux, bin, place in the bin), of which the first
        ``suns`` of a point did not go to the sky."""
        self.smooth(patches, rays - suns, *self.gather(part, patches, suns, rays), (self.node, self.block, self.cosine))

    def gather(self, part, patches, suns, rays, rows=None, parts=None, into=None):
        """All that a map needs of these rays: (box, held), sums over the cells between four neighbouring nodes (direct_source.cu, boxes_of). rows: where the rays of these patches lie in ``part``
        (None: one after the other). parts: (apart, parted), the cells that are left out (default: the map's own). into: such a pair of all patches, to whose sums these are added."""
        run, many, boxes = self.points.program, self.P if patches is None else len(patches), (NODES - 1) ** 2
        light = run.struct("Light", side=self.points.side, rays=rays, patches=patches, rows=rows, scale=1., **dict(zip(("red", "green", "blue", "bin", "zz", "pp"), part)))
        box, held = self.empty_boxes(many) if into is None else into
        run.boxes_of(many * boxes, light, self.points.asked(patches, rays), self._parts(parts), suns, int(into is not None), box, held)
        return box, held

    def empty_boxes(self, many):
        return tuple(torch.empty((many * (NODES - 1) ** 2, n), dtype=torch.float32, device=self.points.car.device) for n in (BOX, HELD))

    def _parts(self, parts):
        return self.points.program.struct("Parts", **dict(zip(("apart", "parted"), (self.apart, self.parted) if parts is None else parts)))

    def smooth(self, patches, skies, box, held, onto, parts=None):
        """The map of the patches (None: all) from the sums of gather(), of ``skies`` rays a point, onto (node, block, cosine) of all patches. Returns the planes [patches, 9]."""
        run, many, new = self.points.program, self.P if patches is None else len(patches), lambda *shape: torch.empty(shape, dtype=torch.float32, device=self.points.car.device)
        light = run.struct("Light", side=self.points.side, rays=skies, patches=patches, **dict.fromkeys(("red", "green", "blue", "bin", "zz", "pp", "rows")), scale=1.)
        parts, (node, block, cosine) = self._parts(parts), onto
        plane, means, ray, blocks = new(many, 9), new(many * NODES ** 2, MEANS), new(many, NODES ** 2), new(many * BLOCKS ** 2, IN_BLOCKS)
        run.plane_of(many, light, parts, skies, box, held, FAR[0], plane, cosine)
        run.around_nodes(many * NODES ** 2, light, parts, skies, box, held, plane, means)
        run.nodes_kept(many * NODES ** 2, light, plane, means, FAR[1], node, ray)
        run.in_blocks(many * BLOCKS ** 2, light, parts, skies, box, held, node, ray, blocks)
        run.blocks_kept(many * BLOCKS ** 2, light, blocks, FAR[2], block)
        return plane

    def less(self, part, patches, suns, rays, rows, stood):
        """The maps of the patches: ``stood``, (node, block, cosine, plane) of all patches, past the shapes that stand, less what these rays bring, which moving shapes take of it."""
        run = self.points.program
        if self._taken is None:
            self._taken = tuple(torch.empty_like(x) for x in (self.node, self.block, self.cosine))
        plane = self.smooth(patches, rays - suns, *self.gather(part, patches, suns, rays, rows), self._taken)
        light = run.struct("Light", side=self.points.side, rays=rays, patches=patches, **dict.fromkeys(("red", "green", "blue", "bin", "zz", "pp", "rows")), scale=1.)
        layers = lambda *x: run.struct("Layers", **dict(zip(("node", "block", "cosine", "plane"), x)))
        run.less(len(patches) * 3 * (NODES ** 2 + BLOCKS ** 2), light, layers(*stood), layers(*self._taken, plane), self.node, self.block, self.cosine)

    def finish(self):
        """All patches have their maps of the present poses."""
        self.revision = self.points.car.pose_revision

    def follow(self, seed=0):
        """The maps at the carrier's present poses, for a camera that looks at a state from before an edit: asks the sky alone."""
        if self.revision == self.points.car.pose_revision:
            return
        self.aim()
        self.take(self.points.ask_apart(seed, None, 0, self.rays), None, 0, self.rays)
        self.finish()

    def given(self, program):
        """The kernels' ``SkyMap`` for a program whose source includes sky_map.cuh."""
        if program not in self._given:
            self._given[program] = program.struct("SkyMap", node=self.node, block=self.block, cosine=self.cosine, parted=self.parted, apart=self.apart, view=self.view,
                                                  side=self.points.side, fields=self.light.fields)
        return self._given[program]

    def read(self, patch, uv):
        """The irradiance [n, 3] of the maps at the places uv [n, 2] (float32) of the patches (int32)."""
        E = torch.empty((len(patch), 3), dtype=torch.float32, device=patch.device)
        self.points.program.reads(len(patch), self.given(self.points.program), patch, uv, E)
        return E

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.view, self.node, self.block, self.cosine, self.apart, self.parted) if x is not None)
