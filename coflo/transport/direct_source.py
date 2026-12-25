"""The source state from points of the surfaces that receive it: s without packets.

``coflo.transport.coupling.source_state`` follows packets from the emitters to where they land. What a node of the state
receives is then an estimate from the few packets that happened to land around it, another one with every draw. Here the
state is asked from the other side: at fixed points of every patch, the light that arrives straight from the sources is the
camera's next-event estimate (coflo.physical.emission.direct_light: spots, area emitters, environment; its shadow ray meets
the scene as it stands, so whatever blocks is seen, an object resting on the patch among it), and

  flux of a point  =  area of its cell  x  radiance / density of the direction  x  cos

goes to the state at the point's place on the patch and at the direction's place in its bin.

The points are the centres of side x side cells of the patch's chart, ``side`` a multiple of the intervals between the
state's spatial nodes: the sums of the hats over the points then are the hats' own masses, and an even irradiance gives an
even state. A point sees a spot in one direction, so the light of spots carries no noise at all, only the raster of the cells
along a hard shadow. Of the area emitters every point sees one point, taken from a sequence of low discrepancy that runs
through the cells along a curve on which neighbours stay together, so that every small block of cells sees all of an emitter.
That is enough for the flux at a node; a patch that keeps the direction needs the emitter's image at the node, and its points
see ``rays`` points each. These numbers are the same in every build: where an edit changes nothing of the light, the state
keeps its values.

What belongs to the surfaces is made once per carrier: the points with their frames, in the rest frames of the surfaces, the
areas of the cells, the hats' weights at the points. The poses enter the kernel as matrices.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

from ..physical.emission import direct_light
from .link_coupling import hat_stencil
from .links import rest_frames, rest_poses

DT = torch.float64
GOLDEN = (.7548776662466927, .5698402909980532)     # the additive recurrence of low discrepancy in two dimensions
SEEDS = (math.sqrt(2) - 1, math.sqrt(3) - 1)        # .. and from seed to seed: steps of the same recurrence would only hand a cell its neighbours' points


class _Pick:
    """In place of the random stream of direct_light: the number that picks one of the spots."""

    def __init__(self, number):
        self.number = number

    def next_float32(self):
        return mi.Float(self.number)


class DirectSource:
    def __init__(self, carrier, side=36, rays=16, seed=0):
        """side: cells of a patch along u and v (a multiple of the state's node intervals, 6 for the incident lattice).
        rays: points on the area emitters that a point of a full patch of a split state sees."""
        car = self.car = carrier
        dev, P = car.device, int(car.NP)
        self.side, self.cells, self.rays = int(side), int(side) ** 2, int(rays)
        g = (torch.arange(self.side, dtype=DT, device=dev) + .5) / self.side
        i, j = (k.reshape(-1) for k in torch.meshgrid(*(torch.arange(self.side, device=dev),) * 2, indexing="ij"))
        self.uv = torch.stack((g[i], g[j]), -1).float()                                         # [cells, 2], u index first
        patch = torch.arange(P, device=dev).repeat_interleave(self.cells)
        x, n, t = rest_frames(car, patch, g[i].repeat(P), g[j].repeat(P))
        numbers = lambda v: mi.Float(v.float().reshape(-1).contiguous())
        self.points = numbers(torch.cat((x, n, t), 1))
        # the area of the cells: the chart's density varies along u only
        q = torch.full((P * self.side, 4), .5, dtype=DT, device=dev)
        q[:, 0] = g.repeat(P)
        density = car.chart_density(torch.arange(P, device=dev).repeat_interleave(self.side), q).view(P, self.side).clamp_min(0)
        share = density / density.sum(1, keepdim=True).clamp_min(1e-300)
        self.area = numbers(car.patch_area[:, None] * share / self.side)
        # numbers for the point on an area emitter: one sequence along the cells' curve, shifted per patch
        code = sum((((i >> b) & 1) << (2 * b + 1)) | (((j >> b) & 1) << (2 * b)) for b in range(8))
        self.along = numbers(torch.stack([torch.fmod(code.to(DT) * a, 1.) for a in GOLDEN], -1))
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        self.shift = numbers(torch.rand((P, 2), dtype=DT, device=dev, generator=gen))
        self.surface = mi.UInt32(mi.Int32(car.patch_surface.to(torch.int32).contiguous()))
        self._weights = {}

    # ------------------------------------------------------------------------------------------------ the light
    def _arriving(self, adapter, seed, patches=None, rays=1):
        """The light of the sources at the points of the patches (default: all), one part for every spot, one for all emitters
        of the scene: flux [n, 3], direction bin [n] and place in the bin [n, 2], n = patches x cells x rays."""
        car, F, U = self.car, mi.Float, mi.UInt32
        pose = F(rest_poses(car)[:, :3].float().reshape(-1).contiguous())
        lane = dr.arange(U, (int(car.NP) if patches is None else len(patches)) * self.cells * rays)
        point = lane // rays if rays > 1 else lane
        patch = point // self.cells
        cell = point - patch * self.cells
        if patches is not None:
            patch = dr.gather(U, U(mi.Int32(patches.to(torch.int32))), patch)
        surface = dr.gather(U, self.surface, patch)
        m = [dr.gather(F, pose, surface * 12 + k) for k in range(12)]
        get = lambda k: [dr.gather(F, self.points, (patch * self.cells + cell) * 9 + k + a) for a in range(3)]
        turn = lambda v: mi.Vector3f(*(m[4 * a] * v[0] + m[4 * a + 1] * v[1] + m[4 * a + 2] * v[2] for a in range(3)))
        n, t = turn(get(3)), turn(get(6))
        si = dr.zeros(mi.SurfaceInteraction3f, dr.width(lane))
        si.p = mi.Point3f(turn(get(0)) + mi.Vector3f(m[3], m[7], m[11]))
        si.n = mi.Normal3f(n)
        si.sh_frame = mi.Frame3f(n)
        area = dr.gather(F, self.area, patch * self.side + cell // self.side) / rays
        spots = len(adapter.spots)
        sample = None
        if not spots:
            number = [dr.gather(F, self.along, cell * 2 + k) * rays + dr.gather(F, self.shift, patch * 2 + k)
                      + dr.opaque(F, math.fmod(seed * SEEDS[k], 1.)) for k in range(2)]
            if rays > 1:                                                               # the numbers of one point follow each other
                number = [x + F(lane - point * rays) * GOLDEN[k] for k, x in enumerate(number)]
            sample = mi.Point2f(*(dr.minimum(x - dr.floor(x), 1 - 2 ** -24) for x in number))
        nz, nphi, b = car.nz, car.nphi, dr.cross(n, t)
        for k in range(max(spots, 1)):
            w, value, lit = direct_light(adapter, si, _Pick((k + .5) / max(spots, 1)), mi.Bool(True), sample=sample)
            c = dr.dot(w, n)
            flux = mi.Color3f(value) * dr.select(lit & (c > 0), c * area / max(spots, 1), 0.)
            z = dr.clamp(c, 0., 1.)                                                    # SurfaceCarrier.direction_coords
            turns = (dr.atan2(dr.dot(w, b), dr.dot(w, t)) + math.pi) / (2 * math.pi) * nphi
            ring, sector = dr.clamp(dr.floor(z * nz), 0., nz - 1.), dr.clamp(dr.floor(turns), 0., nphi - 1.)
            low, high = ring / nz, (ring + 1) / nz
            out = (flux[0], flux[1], flux[2], mi.Int32(ring * nphi + sector),
                   dr.clamp((z * z - low * low) / (high * high - low * low), 0., 1.), dr.clamp(turns - sector, 0., 1.))
            dr.eval(*out)
            out = [v.torch() for v in out]
            yield torch.stack(out[:3], -1), out[3], torch.stack(out[4:], -1)

    # ------------------------------------------------------------------------------------------------ the state
    def add(self, adapter, incident, seed=0, unread=None):
        """incident += s at the poses at which the adapter's scene and the carrier stand. seed: other points on the area
        emitters. unread: patches (indices) whose rows nobody reads by direction; one ray a point is enough there. Returns the state."""
        if not hasattr(incident, "split"):
            for flux, bins, place in self._arriving(adapter, seed):
                for k in torch.nonzero(flux.sum(-1) > 0)[:, 0].split(1 << 20):
                    q = torch.cat((self.uv[k % self.cells], place[k]), 1)
                    incident.add(k // self.cells, bins[k].long(), q.to(DT), flux[k])
            return incident
        fine = ~incident.split.flat                                     # patches that take several rays a point
        if unread is not None:
            fine[unread] = False
        if len(adapter.spots) or self.rays == 1 or not bool(fine.any()):
            for part in self._arriving(adapter, seed):
                self._lay(incident, *part)
            return incident
        rest, fine = torch.nonzero(~fine)[:, 0], torch.nonzero(fine)[:, 0]
        for part in self._arriving(adapter, seed, rest):
            self._lay(incident, *part, patches=rest)
        for some in fine.split(max(1, (1 << 22) // (self.cells * self.rays))):
            for part in self._arriving(adapter, seed, some, self.rays):
                self._lay(incident, *part, patches=some, rays=self.rays)
        return incident

    def _hats(self, nodes):
        """The spatial nodes [cells, 4] around the points, their weights, and all weights as a matrix [nodes^2, cells]."""
        if nodes not in self._weights:
            if self.side % (nodes - 1):
                raise ValueError("the cells must divide the intervals between the state's nodes")
            at, w = hat_stencil(self.uv, nodes)
            full = torch.zeros((nodes ** 2, self.cells), device=w.device).scatter_add_(0, at.T, w.T)
            self._weights[nodes] = at, w, full
        return self._weights[nodes]

    def _lay(self, incident, flux, bins, place, patches=None, rays=1):
        """The fluxes of _arriving(.., patches, rays) into a split state: on the flat patches (all of them are among
        ``patches`` when rays is 1) a product with the hats' weights, on the full ones node by node; the bin moments, where the
        state keeps them."""
        car, split, C = self.car, incident.split, self.cells
        S, A = incident.nodes
        at, w, hats = self._hats(S)
        flux = flux.to(incident.dtype)
        if rays == 1 and len(split.flat_patches):
            on = split.flat_patches if patches is None else torch.nonzero(split.flat[patches])[:, 0]
            incident.flat.add_(torch.matmul(hats, flux.view(-1, C, 3)[on]))
        lit = torch.nonzero(flux.sum(-1) > 0)[:, 0]
        point = torch.div(lit, rays, rounding_mode="floor")
        patch = torch.div(point, C, rounding_mode="floor")
        cell = point - patch * C
        if patches is not None:
            patch = patches[patch]
        if incident.moments is not None:
            q = torch.cat((torch.ones_like(place[lit, :1]), self.uv[cell], place[lit]), 1)
            to = (patch * car.NB + bins[lit])[:, None] * 5 + torch.arange(5, device=lit.device)
            incident.moments.index_add_(0, to.reshape(-1), (q[:, :, None] * flux[lit][:, None, :]).reshape(-1, 3))
        if incident.full is not None:
            on = torch.nonzero(~split.flat[patch])[:, 0]
            k, p, cell = lit[on], patch[on], cell[on]
            ia, wa = hat_stencil(place[k], A)
            node = ((split.row[p] * car.NB + bins[k]) * S * S)[:, None] + at[cell]                       # [n, 4]
            to = (node[:, :, None] * (A * A) + ia[:, None, :]).reshape(-1)
            part = (w[cell][:, :, None] * wa[:, None, :])[..., None] * flux[k][:, None, None, :]
            incident.full.values.index_add_(0, to, part.reshape(-1, 3))
