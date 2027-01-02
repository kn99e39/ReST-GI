"""The light that arrives straight from the sources on the patches that stand, kept while other shapes move.

A build asks at the points of every patch what light arrives there (coflo.transport.direct_source). On a patch that stands almost all of it is what it was a frame ago. Light adds up, so

    light now  =  light past the shapes that stand  -  what the moving shapes take of it

at every point, for every ray (direct_source.cu, ``counts``: a ray is taken where a moving shape is in its way and nothing that stands). The first part changes when a shape moves that never
moved before, or a light does; it is gathered once, with many rays, and noise is all but gone from it. The second part is asked at every build. It is small where the moving shapes are,
as seen from the patch, and so is its noise: nothing at all where they are not in the way. Nothing here is out of date: at every build the sum of the two is an estimate of the light at the present
poses, as one that asks everything anew.

    points.standing = StandingLight(points)         # points: a DirectSource on a scene for kernels. Its add() uses it from then on

Which shapes move is the kernel scene's division (coflo.physical.scene_kernel, ``loose``): one that moved once is a moving shape from then on, wherever it stands later. The patches of moving shapes
ask all their light at every build, as before.

The gathering. ``first`` passes over the points (one ray a point to the whole, or one to the sun and one to the sky) when the division is new, and one more at every build until there are ``passes``.
The state then is the sum of the passes over their number; the maps of the sky (coflo.transport.sky_map) are smoothed anew from the sums of all passes.

Where an emitter is among the moving shapes and the light is asked as one whole (no ``sky`` on the points), the light past the standing ones is no steady thing: nothing is kept then. Asked in two parts
(coflo.physical.sky_light, with or without an environment) the light of the emitters that stand is kept, and that of those that move is asked at every build.
"""

import numpy as np
import torch

from ..physical.cuda_kernel import on_host, upload
from .direct_source import STOOD
from .split_states import SplitField


class StandingLight:
    def __init__(self, points, passes=64, first=8):
        """points: a coflo.transport.direct_source.DirectSource with a kernel scene. passes, first: see the module text."""
        if points.scene is None:
            raise ValueError("the points need a scene for kernels")
        self.points, self.passes, self.first = points, int(passes), max(1, int(first))
        self.count, self.sum, self.maps, self._of = 0, None, None, None         # passes gathered; their sum, a split state; (node, block, cosine, plane) of the sky; what they belong to
        self.found, self.lit, self._cones, self._can = None, None, None, None   # with a sky: from which of its fields, and whether from the sun, light has come to a patch; the patches with any ([NP] bool)

    def follow(self, incident, unread):
        """Brings the light past the shapes that stand to the present division of the scene, one more pass included where some are missing. incident: a split state of the kind that is asked for.
        Returns the patches that stand (``stands``, [NP] bool; the others: ``moves``), or None where nothing can be kept."""
        points, sky = self.points, self.points.sky
        points.scene.follow()
        if points.scene.lights_move and sky is None:
            return self.leave()
        of = points.scene, points.scene.structures, sky, incident.split, unread, incident.nodes, incident.moments is not None
        if self._of is None or any(a is not b and not (isinstance(a, (int, tuple)) and a == b) for a, b in zip(self._of, of)):
            self._start(incident, sky)
            self._of = of
        if self.count < self.passes:
            if sky is not None:
                sky.aim()
            for _ in range(min(self.passes - self.count, 1 if self.count else self.first)):
                self._pass(unread, sky)
            if sky is not None:
                self._settle(sky)
                if self.count >= self.passes:                                   # (from now on those that never had any are not asked what they lose)
                    self.lit = self.stands & self.found.any(1)
        self._can = None
        return self.stands

    def leave(self):
        """Nothing is kept."""
        self._of = self.sum = None
        if self.points.sky is not None and self.points.sky.stands is not None:
            self.points.sky.divide(None)

    def light_of(self, stand):
        """The light (SkyLight) of the emitters that stand, the environment among them, or of those that move."""
        move = self.points.scene.moving_lights
        return self.points.sky.light if stand and not move.any() else self.points.sky.light.among(~move if stand else move)

    def shaded(self, movers):
        """[NP, 2] (uint8), once a build: the patches that can lose light of the sky, and of the sun, to the moving shapes (their boxes: the kernels' Movers): one of these can stand between the patch and a field from which light has
        come to it (direct_source.cu)."""
        if self._can is None:
            points, light, car = self.points, self.points.sky.light, self.points.car
            if self._cones is None or self._cones[0] is not light:
                x = points.frames[:, :, :3]
                middle = (x.amin(1) + x.amax(1)) / 2
                self._cones = light, light.cones(), torch.cat((middle, ((x - middle[:, None]).norm(dim=2).amax(1) * 1.0001 + 1e-5)[:, None]), 1).contiguous()
            self._can = torch.zeros((int(car.NP), 2), dtype=torch.uint8, device=car.device)
            points.program.shaded(self.found.numel(), points.asked(None, 1), light.fields, self._cones[2], self._cones[1], self.found, movers, self._can)
        return self._can

    def _start(self, incident, sky):
        car = self.points.car
        self.sum = self._boxes = None                                           # (first: a state can be large)
        stands = ~np.isin(on_host(car.patch_surface), self.points.scene.moving_surfaces)
        self.stands, self.moves, self.count = upload(stands, torch.bool), upload(~stands, torch.bool), 0
        self.lit = self.stands
        self.found = None if sky is None else torch.zeros((int(car.NP), sky.light.fields + 1), dtype=torch.uint8, device=car.device)
        self.sum = SplitField(incident.split, *incident.nodes, moments=incident.moments is not None)
        self.sum.received = torch.zeros(int(car.NP), dtype=torch.float32, device=car.device)
        if sky is not None:
            sky.divide(stands)
            self._boxes = sky.empty_boxes(sky.P).zero_() if sky.has_sky else None
            self.maps = None

    def _pass(self, unread, sky):
        points, seed = self.points, 1 + self.count
        for some, rays in points._kinds(self.sum.split, unread, self.stands, one=points.rays == 1):
            landing, suns = self.sum.landing(unread, some), 1 if sky is None or self.light_of(True).asks else 0
            if sky is None:
                part = points._ask(seed, some, 1, STOOD)
                points._lay(self.sum, part, some, 1, landing, flat=rays == 1)
            else:
                skies = 1 if sky.has_sky else 0
                part = points.ask_apart(seed, some, suns, skies, STOOD, self.found, self.light_of(True))
                points._lay(self.sum, part, some, suns + skies, landing, flat=rays == 1)
                sky.gather(part, some, suns, suns + skies, parts=sky.within, into=self._boxes)
            del part
            if landing is not None:
                self.sum.take(landing)
            del landing
        self.count += 1

    def _settle(self, sky):
        """The maps of the sky from the sums of all passes."""
        if not sky.has_sky:
            return
        if self.maps is None:
            self.maps = tuple(torch.zeros_like(x) for x in (sky.node, sky.block, sky.cosine)) + (None,)
        plane = sky.smooth(None, self.count, self._boxes / self.count, self.maps[:3], parts=sky.within)
        self.maps = *self.maps[:3], plane

    @property
    def whole(self):
        """Whether all passes are gathered: the light does not change any more."""
        return self.count >= self.passes

    def light(self):
        """The light past the shapes that stand as a state of its own."""
        out = SplitField.unset(self.sum.split, self.sum.nodes)
        torch.mul(self.sum.values, 1 / self.count, out=out.values)
        return out

    def give(self, incident, lobed=True):
        """incident (zeros) = the light past the shapes that stand, on the patches that stand; and their maps of the sky. lobed=False: nothing on the lobed patches (SplitField.stood)."""
        share, sum, sky = 1 / self.count, self.sum, self.points.sky
        if lobed:
            torch.mul(sum.values, share, out=incident.values)
        else:
            torch.mul(sum.flat, share, out=incident.flat)
            if sum.full is not None:
                torch.mul(sum.full.values, share, out=incident.full.values)
        if incident.moments is not None:
            torch.mul(sum.moments, share, out=incident.moments)
        incident.received = sum.received * share
        if sky is not None and sky.has_sky:
            for x, y in zip((sky.node, sky.block, sky.cosine), self.maps):
                x.copy_(y)

    def nbytes(self):
        held = [] if self.sum is None else [self.sum.values, self.sum.moments, self._boxes, *(self.maps or ())]
        return sum(x.numel() * x.element_size() for x in held if x is not None)
