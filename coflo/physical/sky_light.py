"""The environment of a scene for kernels in two parts: the sun, its brightest spots, and the sky, all the rest of it.

One light sample at a point says little about an environment. In a room that the sun shines into through a window most of the light comes from a hundred-thousandth of
the sphere, and the rest of the samples ask a sky of which the point sees a few hundredths: a pixel with one sample is dark where it asked the sky, and one of a
hundred pixels in the shade is far too bright. The two parts want different ways:

  the sun   is small as seen from everywhere. Its shadows are sharp, and one ray to it finds nearly all there is to know: whoever needs the sharpness asks it by a ray
            of his own (the camera, coflo.rendering.kernel_camera; the source state, coflo.transport.direct_source)
  the sky   is wide, its light changes slowly over a surface, and a point has to look where it sees the sky. The points of the source state do that for every patch,
            and the camera reads what they found (coflo.transport.sky_map)

A direction belongs to the sun where the luminance that arrives from there is above ``level``, else to the sky (sky_light.cuh, ``above``). Every kernel decides that by the
same function of the direction, so the estimates of the two parts add up to one of the whole, whoever makes them. The level is given by a share of the sphere: the brightest
places of the environment that fill this share are the sun. ``share`` says how wide a light may be, all its spots together, that is left to single rays: .001 of the sphere is a
disk of 3.6 degrees around its middle. An environment without bright spots loses next to nothing by the rule, since then a thousandth of the sphere sends a thousandth of
the light. share=0: there is no sun, nor is there one in an environment of one colour; share=1: a map is all sun, and towards_sun draws what tracer::towards draws.

    light = SkyLight(kernel_scene)                      # coflo.physical.scene_kernel.KernelScene
    given = light.given(program)                        # the kernels' ``SkyLight`` for a program whose source includes sky_light.cuh

A scene without an environment has a light of this kind all the same (``has_sky`` False): no sun, a sky that sends nothing, and the emitters that are no environment as before. Who keeps the light of
the sources past the shapes that stand, or the rays that bring it (coflo.transport.standing_light, kept_rays), asks the light in these two parts, and so does it in a room lit by lamps as under a sky (worklog 166).

The sky's directions are drawn field by field: the map is divided into down x across fields, and who knows how much light a patch gets from each of them hands over
the shares (tracer::from_sky). Within a field they follow the luminance of the map, cut at the level.
"""

import copy
import math
from pathlib import Path

import numpy as np
import torch

from .cuda_kernel import Program, upload
from .scene_kernel import G_CHANCE

LUMINANCE = np.array([0.212671, 0.715160, 0.072169])                            # Mitsuba's (sky_light.cuh, above)


def bright_level(luminance, solid, share):
    """The luminance above which the brightest places lie that fill ``share`` of the sphere. solid: the solid angle that a place stands for. (A little above that of the first
    place left out: a wide area of one luminance is all on one side, whatever an interpolation rounds.)"""
    if share <= 0:
        return math.inf
    if share >= 1:
        return -1.
    order = np.argsort(-luminance, kind="stable")
    filled = np.cumsum(solid[order]) / solid.sum()
    return float(luminance[order[min(int(np.searchsorted(filled, share)), len(order) - 1)]]) * (1 + 1e-5)


class SkyLight:
    def __init__(self, scene, share=1e-3, fields=(32, 16)):
        """share: how much of the sphere the sun fills, at most (see the module text). fields: the fields of the map, around and down."""
        parts = scene.parts
        self.scene, self.share, self.has_sky = scene, float(share), parts.sky is not None
        glow = parts.members["glow"].cpu().numpy()
        map_ = getattr(parts, "_map", None) if self.has_sky else None
        if map_ is None:                                                        # the same radiance from everywhere (none without an environment): a map of its own, for the directions alone
            H, W = 65, 129
            radiance = float(glow[parts.sky, 1:4] @ LUMINANCE) if self.has_sky else 0.
            luminance, turn = np.full((H, W), radiance), torch.eye(3, device="cuda").repeat(2, 1, 1).contiguous()
        else:
            luminance, turn = map_["data"].astype(np.float64) @ LUMINANCE * map_["scale"], parts.members["sky_turn"]
            H, W = luminance.shape
        sine = np.sin(np.arange(H) * (math.pi / (H - 1)))[:, None]
        solid = np.broadcast_to(sine, (H, W - 1))                               # (the last column is the first again)
        self.level = math.inf if map_ is None else bright_level(luminance[:, :-1].reshape(-1), solid.reshape(-1), share)
        four = lambda x: .25 * (x[:-1, :-1] + x[:-1, 1:] + x[1:, :-1] + x[1:, 1:])
        # the sun: every cell of the map with a corner above the level (between the corners the map is bilinear: no other cell holds a place above it)
        over = luminance > self.level
        cells = np.flatnonzero(over[:-1, :-1] | over[:-1, 1:] | over[1:, :-1] | over[1:, 1:]) if map_ is not None else np.zeros(0, np.int64)
        marked = np.zeros((H - 1) * (W - 1), bool)
        marked[cells] = True
        light = four(map_["node"]).reshape(-1)[cells] if len(cells) else np.zeros(0)            # (node: the density, 1 in the mean over the map)
        self.sun_total = float(light.sum() / ((H - 1) * (W - 1)))
        self.sun_cells = len(cells) if self.sun_total > 0 else 0
        chance = glow[:, G_CHANCE].astype(np.float64).copy()
        if not self.sun_cells and self.has_sky:
            chance[parts.sky] = 0
            chance /= chance.sum() if chance.sum() > 0 else 1
        # the sky: its density by the luminance cut at the level, field after field
        across, down = min(int(fields[0]), W - 1), min(int(fields[1]), H - 1)
        node = np.minimum(luminance, self.level if self.level >= 0 else 0.) * sine
        node[:, -1] = node[:, 0]
        if not node.sum() > 0:                                                  # (nothing is left to the sky: any density will do)
            node = np.broadcast_to(sine, (H, W)).copy()
        mean = four(node)
        node, mean = node / mean.mean(), mean / mean.mean()
        column = np.arange(W - 1) * across // (W - 1)
        starts = np.searchsorted(column, np.arange(across))
        parts_of_rows = np.add.reduceat(mean, starts, axis=1)                   # [H - 1, across]
        along = np.cumsum(mean, 1)
        before = np.concatenate((np.zeros((H - 1, 1)), along[:, starts[1:] - 1]), 1)
        whole = parts_of_rows[:, column]
        inside = np.where(whole > 0, (along - before[:, column]) / np.where(whole > 0, whole, 1), (np.arange(W - 1) - starts[column] + 1) / np.bincount(column)[column])
        line = np.arange(H - 1) * down // (H - 1)
        tops, tall = np.searchsorted(line, np.arange(down)), int(np.bincount(line).max())
        rows, mass = np.ones((down, across, tall)), np.add.reduceat(parts_of_rows, tops, axis=0)
        for k in range(down):
            part = parts_of_rows[line == k]
            total = mass[k]
            rows[k, :, :len(part)] = np.where(total > 0, np.cumsum(part, 0) / np.where(total > 0, total, 1), (np.arange(len(part)) + 1)[:, None] / len(part)).T
        floats = lambda x: upload(np.ascontiguousarray(x, dtype=np.float32), torch.float32)
        self.fields = across * down
        self.members = dict(
            chance=floats(chance), sun=upload(cells, torch.int32) if self.sun_cells else None, sun_share=floats(np.cumsum(light) / light.sum()) if self.sun_cells else None,
            marked=upload(marked, torch.bool), node=floats(node), cell=floats(inside), row=floats(rows.reshape(-1, tall)), mass=floats(mass.reshape(-1) / ((H - 1) * (W - 1))),
            turn=turn, suns=self.sun_cells, across=across, down=down, tall=tall, width=W, height=H, sun_total=self.sun_total if self.sun_cells else 1.,
            level=min(self.level, 3e38))
        # what towards_sun can draw: the sun, and the emitters that are no environment
        self.asks = bool(chance.sum() > 0)
        self.others = bool(((np.delete(chance, parts.sky) if self.has_sky else chance) > 0).any())
        self._given, self._among = {}, {}

    def among(self, lights):
        """This light with those emitters alone (``lights`` [emitters] bool, on the host; the sun is the environment's) that a ray to the sun or to an emitter may go to. The light of the sky is the same."""
        key = tuple(np.flatnonzero(lights).tolist())
        if key not in self._among:
            out, chance = copy.copy(self), np.where(lights, self.members["chance"].cpu().numpy().astype(np.float64), 0.)
            total, out._given, out._among = chance.sum(), {}, {}
            out.members = dict(self.members, chance=upload(np.ascontiguousarray(chance / (total if total > 0 else 1), dtype=np.float32), torch.float32))
            out.asks, out.others = bool(total > 0), bool(((np.delete(chance, self.scene.parts.sky) if self.has_sky else chance) > 0).any())
            self._among[key] = out
        return self._among[key]

    def cones(self):
        """[fields + 1, 4] (float32): of every field of the sky, and last of the sun, the direction of its middle in the world and the tangent of the angle between it and the farthest place of the field; -1 where that is wide,
        and for the last where other emitters stand beside the sun: light can come from anywhere."""
        m, turn = self.members, self.members["turn"][0].cpu().numpy().astype(np.float64)
        W, H, across, down = m["width"], m["height"], m["across"], m["down"]

        def way(i, j):                                                          # sky_light.cuh, sky_way: the direction of a place of the map, in cells from its corner
            theta, phi = np.asarray(j) / (H - 1) * math.pi, (np.asarray(i) + .5) / (W - 1) * 2 * math.pi
            return np.stack((np.sin(theta) * np.sin(phi), np.cos(theta), -np.sin(theta) * np.cos(phi)), -1) @ turn.T

        def cone(places):
            middle = places.reshape(-1, 3).sum(0)
            middle = middle / max(np.linalg.norm(middle), 1e-30)
            least = float((places.reshape(-1, 3) @ middle).min())
            return np.append(middle, math.sqrt(1 - min(least, 1.) ** 2) / least * 1.001 + 1e-4 if least > .5 else -1.)
        first, s = lambda k, fields, n: (k * n + fields - 1) // fields, np.linspace(0, 1, 5)
        out = [cone(way(*(v.reshape(-1) for v in np.meshgrid(first(c, across, W - 1) * (1 - s) + first(c + 1, across, W - 1) * s, first(r, down, H - 1) * (1 - s) + first(r + 1, down, H - 1) * s))))
               for r in range(down) for c in range(across)]
        sun = np.array([0., 0., 1., -1.])
        if self.sun_cells and not self.others:
            k = m["sun"].cpu().numpy()
            sun = cone(np.stack([way(k % (W - 1) + a, k // (W - 1) + b) for a in (0, 1) for b in (0, 1)]))
        return upload(np.stack((*out, sun)), torch.float32)

    def given(self, program):
        """The kernels' ``SkyLight`` for a program whose source includes sky_light.cuh."""
        if program not in self._given:
            self._given[program] = program.struct("SkyLight", **self.members)
        return self._given[program]

    # ------------------------------------------------------------------------------------------------ the functions of sky_light.cuh, lane by lane (sky_light.cu)
    def _run(self, name, n, *args):
        program = Program(Path(__file__).with_suffix(".cu"))
        getattr(program, name)(n, self.scene.given(program), self.given(program), *args)

    def suns(self, p, r):
        """tracer::towards_sun from the points p with the numbers r [n, 3] (float32): (directions [n, 3], radiance [n, 3], density [n], light [n])."""
        d, L, pdf, light = (torch.empty(shape, dtype=torch.float32, device="cuda") for shape in ((len(p), 3), (len(p), 3), len(p), len(p)))
        light = light.to(torch.int32)
        self._run("suns", len(p), p, r, d, L, pdf, light)
        return d, L, pdf, light

    def skies(self, view, r):
        """tracer::from_sky with the shares view [fields] (up to and with each) and the numbers r [n, 2]: (directions [n, 3], radiance [n, 3], density [n])."""
        d, L, pdf = (torch.empty(shape, dtype=torch.float32, device="cuda") for shape in ((len(r), 3), (len(r), 3), len(r)))
        self._run("skies", len(r), view, r, d, L, pdf)
        return d, L, pdf

    def parts(self, d, at=None):
        """Of the directions d [n, 3]: (the radiance from there, whether it is the sun's, the density with which towards_sun draws it at the points at [n, 3] (None: the origin), its field)."""
        L, density, sun, field = (torch.empty(shape, dtype=torch.float32, device="cuda") for shape in ((len(d), 3), len(d), len(d), len(d)))
        sun, field = sun.to(torch.bool), field.to(torch.int32)
        self._run("parts", len(d), d, at, L, sun, density, field)
        return L, sun, density, field
