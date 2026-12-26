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
That is enough for the flux at a node; a patch whose response tells directions apart needs the emitter's image at the node, and its points
see ``rays`` points each. These numbers are the same in every build: where an edit changes nothing of the light, the state
keeps its values.

What belongs to the surfaces is made once per carrier: the points with their frames, in the rest frames of the surfaces, and the
areas of the cells. The poses enter the kernel as matrices. A split state takes the light in kernels (direct_source.cu); a dense one on
tensors, which is what the tests compare with.
"""

import math
from pathlib import Path

import drjit as dr
import mitsuba as mi
import torch

from ..physical.cuda_kernel import Program
from ..physical.emission import direct_light
from ..physical.interop import array
from .links import rest_frames, rest_poses

DT = torch.float64
GOLDEN = (.7548776662466927, .5698402909980532)     # the additive recurrence of low discrepancy in two dimensions
SEEDS = (math.sqrt(2) - 1, math.sqrt(3) - 1)        # .. and from seed to seed: steps of the same recurrence would only hand a cell its neighbours' points
LANES = 1 << 23                                     # rays of a kernel pass on the patches that see several a point


class _Pick:
    """In place of the random stream of direct_light: the number that picks one of the spots."""

    def __init__(self, number):
        self.number = number

    def next_float32(self):
        return mi.Float(self.number)


class DirectSource:
    def __init__(self, carrier, side=36, rays=16, seed=0):
        """side: cells of a patch along u and v (a multiple of the state's node intervals, 6 for the incident lattice).
        rays: points on the area emitters that a point of a patch sees that is not flat in a split state."""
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
        self.program, self._lists = Program(Path(__file__).with_suffix(".cu")), None

    # ------------------------------------------------------------------------------------------------ the light
    def _arriving(self, adapter, seed, patches=None, rays=1):
        """The light of the sources at the points of the patches (int32; default: all), one part for every spot, one for all emitters
        of the scene: flux (three tensors [n]), direction bin [n] and place in the bin (two), n = patches x cells x rays."""
        car, F, U = self.car, mi.Float, mi.UInt32
        pose = F(rest_poses(car)[:, :3].float().reshape(-1).contiguous())
        lane = dr.arange(U, (int(car.NP) if patches is None else len(patches)) * self.cells * rays)
        point = lane // rays if rays > 1 else lane
        patch = point // self.cells
        cell = point - patch * self.cells
        if patches is not None:
            patch = dr.gather(U, U(array(mi.Int32, patches)), patch)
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
            yield [v.torch() for v in out]

    # ------------------------------------------------------------------------------------------------ the state
    def add(self, adapter, incident, seed=0, unread=None):
        """incident += s at the poses at which the adapter's scene and the carrier stand. seed: other points on the area
        emitters. unread: patches (indices) whose rows nobody reads by direction: one ray a point is enough there, and the numbers of a lobe are left
        out. Returns the state; a split one has ``received`` then, the flux (sum of RGB) that every patch receives [NP]."""
        if not hasattr(incident, "split"):
            for red, green, blue, bins, zz, pp in self._arriving(adapter, seed):
                flux = torch.stack((red, green, blue), -1)
                for k in torch.nonzero(flux.sum(-1) > 0)[:, 0].split(1 << 20):
                    q = torch.stack((*self.uv[k % self.cells].T, zz[k], pp[k]), 1)
                    incident.add(k // self.cells, bins[k].long(), q.to(DT), flux[k])
            return incident
        incident.received = torch.zeros(int(self.car.NP), dtype=torch.float32, device=self.car.device)
        rest, fine = (None, ()) if len(adapter.spots) or self.rays == 1 else self._kinds(incident.split, unread)
        pieces = [(rest, 1)] if rest is None or len(rest) else []
        for some, rays in pieces + [(some, self.rays) for some in fine]:                                # (light by direction takes much room: a piece at a time)
            landing = incident.landing(unread, some)
            for part in self._arriving(adapter, seed, some, rays):
                self._lay(incident, part, some, rays, landing)
            if landing is not None:
                incident.take(landing)
            del landing
        return incident

    def _kinds(self, split, unread):
        """The patches (int32) whose points see one ray, and in pieces those whose points see several. No edit changes them."""
        if self._lists is None or self._lists[0] is not split or self._lists[1] is not unread:
            fine = ~split.flat                                          # (a copy)
            if unread is not None:
                fine[unread] = False
            index = lambda mask: torch.nonzero(mask)[:, 0].to(torch.int32)
            some = [k for k in index(fine).split(max(1, LANES // (self.cells * self.rays))) if len(k)]
            self._lists = split, unread, (index(~fine) if some else None, some)
        return self._lists[2]

    def _lay(self, incident, part, patches, rays, landing):
        """The light of _arriving(.., patches, rays) into a split state, on lobed patches into its ``landing``. The flat patches are among those that see one
        ray a point."""
        car, split, (S, A), run = self.car, incident.split, incident.nodes, self.program
        if self.side % (S - 1):
            raise ValueError("the cells must divide the intervals between the state's nodes")
        if incident.dtype != torch.float32:
            raise TypeError("a split state in single precision is expected")
        many = int(car.NP) if patches is None else len(patches)
        light = run.struct("Light", side=self.side, rays=rays, patches=patches, **dict(zip(("red", "green", "blue", "bin", "zz", "pp"), part)))
        light_apart, plan = (None, None) if landing is None else landing
        state = run.struct("State", NB=car.NB, S=S, A=A, row=split.slots, wholes=len(split.full_patches), lands=None if plan is None else plan.row,
                           flat=incident.flat if len(incident.flat) else None, full=None if incident.full is None else incident.full.values, apart=light_apart, moments=incident.moments)
        sums = torch.empty((many, self.side), dtype=torch.float32, device=car.device)
        run.received(sums.numel(), light, sums)
        if patches is None:
            incident.received += sums.sum(1)
        else:
            incident.received.index_add_(0, patches, sums.sum(1))
        if rays == 1 and len(incident.flat):
            run.flat(many * S * S, light, state)
        if incident.moments is not None or incident.full is not None or landing is not None:
            run.lay(many * self.cells, light, state)
