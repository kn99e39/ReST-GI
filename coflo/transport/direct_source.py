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

Who asks the light depends on the scene. A scene that kernels of this package can trace (coflo.physical.scene_kernel: its ``supported`` is the gate) is
asked by one of them (direct_source.cu, ``arriving``), compiled once: the caller makes the KernelScene and hands it over (``scene``), so that the camera, the
chains and this module share one. Any other scene, and an adapter that lists spots, is asked through Mitsuba in a kernel that Dr.Jit records at every
launch. Points, numbers and densities are the same in both; the map from the numbers to a point of an emitter is the kernel scene's own, so the two
agree as two estimates of one integral do (tests/test_coflo_light_kernels.py).

With ``sky`` (coflo.transport.sky_map.SkyMap) the light of an environment is asked in two parts (coflo.physical.sky_light): every point sends one ray to the sun, or towards the emitters
that are no environment, and rays of its own to the sky, where its patch sees it. The state is the same in the mean and less noisy; what the rays to the sky say is
kept as the map that the camera reads.

With ``standing`` (coflo.transport.standing_light.StandingLight) the light on the patches of the shapes that never moved is kept from build to build, as it comes past the shapes that stand;
what is asked at a build is what the moving shapes take of it, and the light on the moving shapes themselves.
"""

import math
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from ..physical.emission import direct_light
from ..physical.interop import array
from ..physical.ray_kernel import ray_kernel
from .kept_rays import STEPS, KeptRays
from .links import rest_frames, rest_poses
from .lobes import LitShare
from .split_states import Landing

DT = torch.float64
GOLDEN = (.7548776662466927, .5698402909980532)     # the additive recurrence of low discrepancy in two dimensions
SEEDS = (math.sqrt(2) - 1, math.sqrt(3) - 1)        # .. and from seed to seed: steps of the same recurrence would only hand a cell its neighbours' points
LANES = 1 << 23                                     # rays of a kernel pass on the patches that see several a point
NOW, STOOD, TAKEN = 0, 1, 2                         # direct_source.cu: the light through the scene as it is; past the shapes that stand alone; what the moving shapes take of that


class _Pick:
    """In place of the random stream of direct_light: the number that picks one of the spots."""

    def __init__(self, number):
        self.number = number

    def next_float32(self):
        return mi.Float(self.number)


class DirectSource:
    def __init__(self, carrier, side=36, rays=16, seed=0, scene=None, points=1 << 21):
        """side: cells of a patch along u and v (a multiple of the state's node intervals, 6 for the incident lattice).
        rays: points on the area emitters that a point of a patch sees that is not flat in a split state.
        scene: the caller's coflo.physical.scene_kernel.KernelScene of this carrier, where the scene is one that kernels can trace (scene_kernel.supported):
        add() with its adapter then asks the light by a kernel of this module (see the module text). It is an attribute and may be set later. add() brings it
        to the carrier's poses (KernelScene.follow).
        points: how many points a build may ask on all patches together (coflo.transport.kept_rays; what is found once is asked at all of them). What a patch sends counts by its area, so the points are shared out by it, between
        side^2 and (side / 3)^2 a patch (``step``). A scene of so few patches that all of theirs are no more asks all."""
        if scene is not None and scene.carrier is not carrier:
            raise ValueError("the kernel scene belongs to another carrier")
        car = self.car = carrier
        self.scene = scene
        dev, P = car.device, int(car.NP)
        self.side, self.cells, self.rays = int(side), int(side) ** 2, int(rays)
        g = (torch.arange(self.side, dtype=DT, device=dev) + .5) / self.side
        i, j = (k.reshape(-1) for k in torch.meshgrid(*(torch.arange(self.side, device=dev),) * 2, indexing="ij"))
        self.uv = torch.stack((g[i], g[j]), -1).float()                                         # [cells, 2], u index first
        patch = torch.arange(P, device=dev).repeat_interleave(self.cells)
        x, n, t = rest_frames(car, patch, g[i].repeat(P), g[j].repeat(P))
        self._tables = []                                                                       # points, area, along, shift as tensors: Dr.Jit's arrays are these

        def numbers(v):
            self._tables.append(v.float().reshape(-1).contiguous())
            return mi.Float(self._tables[-1])
        self.points = numbers(torch.cat((x, n, t), 1))
        # the area of the cells: the chart's density varies along u only
        q = torch.full((P * self.side, 4), .5, dtype=DT, device=dev)
        q[:, 0] = g.repeat(P)
        density = car.chart_density(torch.arange(P, device=dev).repeat_interleave(self.side), q).view(P, self.side).clamp_min(0)
        share = density / density.sum(1, keepdim=True).clamp_min(1e-300)
        self.area = numbers(car.patch_area[:, None] * share / self.side)
        self.step = self._steps(car.patch_area.double().cpu().numpy(), int(points))             # [NP] on the host
        # numbers for the point on an area emitter: one sequence along the cells' curve, shifted per patch
        code = sum((((i >> b) & 1) << (2 * b + 1)) | (((j >> b) & 1) << (2 * b)) for b in range(8))
        self.along = numbers(torch.stack([torch.fmod(code.to(DT) * a, 1.) for a in GOLDEN], -1))
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        self.shift = numbers(torch.rand((P, 2), dtype=DT, device=dev, generator=gen))
        self.reader = None                                                                      # an event, or None: when who reads the maps of the sky in another stream has done so
        self.sky, self.standing = None, None                                                    # a SkyMap and a StandingLight of these points, or None (see the module text)
        self._surface = car.patch_surface.to(torch.int32).contiguous()
        self.surface = mi.UInt32(mi.Int32(self._surface))
        self.program, self._lists, self._asked, self._lit, self._wide = Program(Path(__file__).with_suffix(".cu")), {}, None, LitShare(), {}
        self._kept = KeptRays(self)

    def _steps(self, area, points):
        """[NP] int: of how many cells along an axis one is asked at a build."""
        steps = [s for s in STEPS if self.side % s == 0]
        least, low, high = self.cells / steps[-1] ** 2, 0., self.cells / max(area[area > 0].min(initial=1.), 1e-30)
        if len(area) * self.cells <= points:
            return np.ones(len(area), dtype=np.int64)
        for _ in range(100):                                                                    # points an area, so that all have ``points`` together, no patch more than all of its cells or fewer than the least
            middle = (low + high) / 2
            low, high = (low, middle) if np.clip(middle * area, least, self.cells).sum() > points else (middle, high)
        want = np.clip(low * area, least, self.cells)
        return np.array(steps)[np.abs(np.log(want[:, None] / (self.cells / np.array(steps) ** 2))).argmin(1)]

    # ------------------------------------------------------------------------------------------------ the light
    def _arriving(self, adapter, seed, patches=None, rays=1):
        """The light of the sources at the points of the patches (int32; default: all), one part for every spot, one for all emitters
        of the scene: flux (three tensors [n]), direction bin [n] and place in the bin (two), n = patches x cells x rays."""
        if self.on_kernels(adapter):
            yield self._ask(seed, patches, rays)
            return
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

    def on_kernels(self, adapter):
        """Whether the light of this adapter is asked by this module's kernel on the caller's kernel scene (``scene``): where there is one and the adapter lists no
        spots (the kernels know the emitters of the Mitsuba scene, which an adapter's spots replace). Else through Mitsuba."""
        if self.scene is None or len(adapter.spots):
            return False
        if self.scene.adapter is not adapter:
            raise ValueError("the kernel scene belongs to another adapter")
        return True

    @property
    def frames(self):
        """[NP, cells, 9]: the points with their normals and tangents, in the rest frames of their surfaces."""
        return self._tables[0].view(int(self.car.NP), self.cells, 9)

    def pose_of(self, surface, world):
        """[4, 4] on the host: the rigid motion from the rest frame of a surface to where ``world`` (a matrix of carrier.world) puts it (rest_poses, of one)."""
        rest_poses(self.car)
        return (world.cpu() @ self.car.__dict__["_rest_poses"]["unstretch"][surface]).numpy()

    def asked(self, patches, rays, seed=0, step=1):
        """The kernels' ``Points`` for these patches (int32; None: all) with so many rays a point, at the present poses. step: one of so many cells squared is asked."""
        car, run = self.car, self.program
        self.scene.follow()
        if self._asked is None:
            frame, area, along, shift = self._tables
            self._asked = run.struct("Points", frame=frame, area=area, along=along, shift=shift, surface=self._surface, pose=None, patches=None, side=self.side, rays=1, step=1,
                                     nz=int(car.nz), nphi=int(car.nphi), turn=0., other=0.), None
        points, revision = self._asked
        if revision != car.pose_revision:
            points.set(pose=rest_poses(car)[:, :3].float().contiguous())
            self._asked = points, car.pose_revision
        return points.set(patches=patches, rays=rays, step=step, turn=math.fmod(seed * SEEDS[0], 1.), other=math.fmod(seed * SEEDS[1], 1.))

    def _launch(self, name, patches, rays, seed, *more, after=()):
        n, run = (int(self.car.NP) if patches is None else len(patches)) * self.cells * rays, self.program
        points = self.asked(patches, rays, seed)
        out = [torch.empty(n, dtype=torch.int32 if k == 3 else torch.float32, device=self.car.device) for k in range(6)]
        ray_kernel(run, name)(n, self.scene.given(run), *more, points, *after, *out)
        return out

    def _ask(self, seed, patches, rays, light=NOW):
        """_arriving on the kernel scene (direct_source.cu, ``arriving``): the one part of a scene's emitters. light: NOW, STOOD or TAKEN."""
        return self._launch("arriving", patches, rays, seed, after=(light,))

    def ask_apart(self, seed, patches, suns, skies, light=NOW, found=None, lamps=None):
        """The light in two parts (``sky``): every point has ``suns`` rays to the sun and to the emitters that are no environment, and then ``skies`` rays to the sky, by the
        shares of its fields that the patch has (SkyMap.aim). light: NOW, STOOD or TAKEN. found: [NP, fields + 1] (uint8) or None: set where a patch gets light from a field of the sky (the last: from the sun).
        lamps: the SkyLight of the emitters that are asked (default: of all)."""
        return self._launch("arriving_apart", patches, suns + skies, seed, (self.sky.light if lamps is None else lamps).given(self.program), after=(light, self._halves(patches, suns), found))

    def _halves(self, patches, suns, step=1):
        return self.program.struct("Halves", view=self.sky.view, suns=suns, points=(int(self.car.NP) if patches is None else len(patches)) * (self.cells // step ** 2))

    def _ask_shaded(self, seed, patches, suns, skies):
        """ask_apart(seed, patches, suns, skies, TAKEN) for patches that stand, by those rays alone that a moving shape can stop: light has come from there past the shapes that stand (StandingLight.found), and the ray meets the box of
        a moving shape. The launch is as wide as the one before it and an eighth more. Returns the numbers of _launch, and what finishes them: a function to call when the device has been waited for, which asks the
        rays beyond that and says whether there were any."""
        run, scene, rays = self.program, self.scene, suns + skies
        boxes = scene.moving_boxes()
        movers = run.struct("Movers", boxes=upload(boxes, torch.float32), count=len(boxes))
        can = self.standing.shaded(movers)
        n, points, halves, light = len(patches) * self.cells * rays, self.asked(patches, rays, seed), self._halves(patches, suns), self.sky.light.given(run)
        out = [torch.empty(n, dtype=torch.int32 if k == 3 else torch.float32, device=self.car.device) for k in range(6)]
        listed, tally, wide = torch.empty(n, dtype=torch.int32, device=self.car.device), torch.zeros(1, dtype=torch.int32, device=self.car.device), min(n, self._wide.get(rays, n))
        run.picked(n, scene.given(run), light, points, halves, can, movers, *out[:3], listed, tally)
        ask = lambda first, lanes: ray_kernel(run, "taken_apart")(lanes, scene.given(run), light, self.asked(patches, rays, seed), halves, listed, first, tally, *out)
        ask(0, wide)

        def finish():
            many = int(tally)
            self._wide[rays] = many + many // 8 + 4096
            if many > wide:
                ask(wide, many - wide)
            return many > wide
        return out, finish

    # ------------------------------------------------------------------------------------------------ the state
    def add(self, adapter, incident, seed=0, unread=None):
        """incident += s at the poses at which the adapter's scene and the carrier stand. seed: other points on the area
        emitters. unread: patches (indices) whose rows nobody reads by direction: one ray a point is enough there, and the numbers of a lobe are left
        out. Returns the state; a split one has ``received`` then, the flux (sum of RGB) that every patch receives [NP], and knows the patches that receive none (``unlit``)."""
        return self.ahead(adapter, incident, seed, unread)()

    def ahead(self, adapter, incident, seed=0, unread=None, apart=False):
        """add() in two steps, for a caller whose device has nothing else to do yet: sends off what it can and returns a function that gives the state (coflo.transport.kept_rays; where that does not serve
        all is done here). The poses must not change in between. apart: the state may hold on its lobed patches the difference from the light that stands alone (split_states.Stood): for who reads it by
        SplitResponse.respond; ``incident`` is then one of ``blank``."""
        if not hasattr(incident, "split") or not self.on_kernels(adapter) or self.sky is None or self.standing is None or not self._kept.serves(incident, unread):
            state = self._added(adapter, incident, seed, unread)
            return lambda: state
        incident.received = torch.zeros(int(self.car.NP), dtype=torch.float32, device=self.car.device)
        self._leave_out(unread, incident.moments is not None)
        stands = self.standing.follow(incident, unread)
        self.sky.aim()
        if stands is None or not self.scene.loose:
            state = self._added(adapter, incident, seed, unread, stands)
            return lambda: state
        ready = self._kept.start(incident, unread, seed, apart)
        self.sky.finish()                                                                               # (its maps are on their way: who launches something now finds them; see ``builds``)

        def finish():
            incident = ready()
            incident.unlit = incident.received == 0
            incident.received.clamp_(min=0.)                                                            # (where all is taken away the difference of two sums is left)
            return incident
        return finish

    def _leave_out(self, patches, asked):
        """The maps of the sky are not brought to the poses for these patches (indices; None: for all of them they are); asked: a generator asks for their light, and they are looked at with fewer rays."""
        kept = self.__dict__.setdefault("_left_out", (None, None, None))
        if kept[0] is not patches or kept[2] != asked:
            some = None
            if patches is not None and len(patches):
                some = np.zeros(int(self.car.NP), dtype=bool)
                some[on_host(patches)] = True
            self._left_out = patches, some, asked
            self.sky.view = None                                                                        # (from now on others are looked at: all of them once)
        self.sky.blind, self.sky.dull = (None, self._left_out[1]) if asked else (self._left_out[1], None)

    def blank(self, make, split, moments):
        """An empty incident state for ``ahead(.., apart=True)``: a new one of make(), or the one that is kept for the differences from the light that stands."""
        return make() if self.standing is None or self.sky is None else self._kept.blank(make, split, moments)

    @property
    def builds(self):
        """How often the maps of the sky were made by rays that are kept: another number after ``ahead`` was finished says that they were made once more, and what was launched in between has read the first."""
        return self._kept.made

    def _added(self, adapter, incident, seed, unread, stands=False):
        """add() without the rays that are kept. stands: what StandingLight.follow answered for this build, where it was asked already."""
        if not hasattr(incident, "split"):
            for red, green, blue, bins, zz, pp in self._arriving(adapter, seed):
                flux = torch.stack((red, green, blue), -1)
                for k in torch.nonzero(flux.sum(-1) > 0)[:, 0].split(1 << 20):
                    q = torch.stack((*self.uv[k % self.cells].T, zz[k], pp[k]), 1)
                    incident.add(k // self.cells, bins[k].long(), q.to(DT), flux[k])
            return incident
        incident.received = torch.zeros(int(self.car.NP), dtype=torch.float32, device=self.car.device)
        if self.sky is not None:
            self.sky.taken = None                                                                       # (the maps are whole, and of all patches)
            self._leave_out(None, False)
        own = self.on_kernels(adapter)
        sky, standing = (self.sky, self.standing) if own else (None, None)
        if stands is False:
            stands = None if standing is None else standing.leave() if self.scene.lights_move else standing.follow(incident, unread)      # (None: nothing is kept)
        if sky is not None:
            sky.aim()
        if stands is not None:
            standing.give(incident)
        for some, rays in self._kinds(incident.split, unread, None if stands is None else standing.moves, one=len(adapter.spots) or self.rays == 1):
            landing = incident.landing(unread, some)
            if sky is None:
                for part in self._arriving(adapter, seed, some, rays):
                    self._lay(incident, part, some, rays, landing, flat=rays == 1)
            else:
                suns, skies = self._ways(rays)
                part = self.ask_apart(seed, some, suns, skies)
                self._lay(incident, part, some, suns + skies, landing, flat=rays == 1)
                sky.take(part, some, suns, suns + skies)
            part = None
            if landing is not None:
                incident.take(landing)
            del landing
        if stands is not None and self.scene.loose:
            for some, rays in self._kinds(incident.split, unread, stands if sky is None else standing.lit, one=self.rays == 1):
                self._take_away(incident, seed, unread, some, rays)
        incident.unlit = incident.received == 0
        if stands is not None:
            incident.received.clamp_(min=0.)                                                            # (where all is taken away the difference of two estimates is left)
        if sky is not None:
            sky.finish()
        return incident

    def _ways(self, rays, light=None):
        """How many of the rays of a point go to the sun (or the emitters that are no environment), and how many to the sky, where a point would have ``rays`` to the whole. (The sun is as good
        as one direction: one ray finds it.) light: of these emitters (default: of all)."""
        light = self.sky.light if light is None else light
        return (rays if light.others else 1) if light.asks else 0, self.sky.rays if rays == 1 else self.sky.fine

    def _take_away(self, incident, seed, unread, some, rays):
        """incident -= what the moving shapes take of the light on the patches ``some``, which stand (StandingLight); and so for the maps of the sky."""
        run, sky = self.program, self.sky
        suns, skies = (rays, 0) if sky is None else self._ways(rays)
        part, finish = (self._ask(seed, some, rays, TAKEN), lambda: False) if sky is None else self._ask_shaded(seed, some, suns, skies)
        light = run.struct("Light", side=self.side, rays=suns + skies, patches=some, rows=None, scale=1., **dict(zip(("red", "green", "blue", "bin", "zz", "pp"), part)))
        sums = torch.empty((len(some), self.side), dtype=torch.float32, device=self.car.device)
        run.received(sums.numel(), light, sums)
        rows = torch.nonzero(sums.sum(1) > 0)[:, 0]                                                     # (waits for the device: most patches lose nothing, and all that follows is for the others)
        if finish():                                                                                    # (some rays had no lane)
            run.received(sums.numel(), light, sums)
            rows = torch.nonzero(sums.sum(1) > 0)[:, 0]
        if not len(rows):
            return
        patches, rows = some[rows], rows.to(torch.int32)
        landing = None
        if incident.held:
            plan = Landing(incident.split, unread, patches)
            if plan.count:
                plan.lit = self._lit                                                                    # (the share of the nodes that such light meets: from the build before)
                landing = incident.landing(plan=plan)
        self._lay(incident, part, patches, suns + skies, landing, flat=rays == 1, rows=rows, scale=-1.)
        if sky is not None:
            sky.less(part, patches, suns, suns + skies, rows, self.standing.maps)
        if landing is not None:
            incident.take(landing)

    def _kinds(self, split, unread, among=None, one=False):
        """[(patches (int32), rays)]: the patches whose points see one ray, together, and in pieces those whose points see several (light by direction takes much room). among: of these patches alone
        ([NP] bool; None: of all, and the one list of all is None). one: a point sees one ray everywhere. Kept for the lists that are asked for again, by the mask itself (the same tensor, not one of the
        same values: to make a list waits for the device): no edit of a pose changes them."""
        if one and among is None:
            return [(None, 1)]
        kept = self._lists.get((id(among), one))
        if kept is None or kept[0] is not split or kept[1] is not unread or kept[2] is not among:
            fine = torch.zeros_like(split.flat) if one else ~split.flat     # (a copy)
            if unread is not None:
                fine[unread] = False
            index = lambda mask: torch.nonzero(mask if among is None else mask & among)[:, 0].to(torch.int32)
            some = [(k, self.rays) for k in index(fine).split(max(1, LANES // (self.cells * self.rays))) if len(k)]
            rest = index(~fine)
            if len(self._lists) > 8:
                self._lists.clear()
            kept = self._lists[id(among), one] = split, unread, among, ([(rest if some or among is not None else None, 1)] if len(rest) else []) + some
        return kept[3]

    def _lay(self, incident, part, patches, rays, landing, flat=True, rows=None, scale=1.):
        """The light of _arriving(.., patches, rays) into a split state, on lobed patches into its ``landing``. flat: whether flat patches are among these. rows: where the light of these patches lies
        in ``part`` (None: one after the other). scale: what it counts for."""
        car, split, (S, A), run = self.car, incident.split, incident.nodes, self.program
        if self.side % (S - 1):
            raise ValueError("the cells must divide the intervals between the state's nodes")
        if incident.dtype != torch.float32:
            raise TypeError("a split state in single precision is expected")
        many = int(car.NP) if patches is None else len(patches)
        light = run.struct("Light", side=self.side, rays=rays, patches=patches, rows=rows, scale=float(scale), **dict(zip(("red", "green", "blue", "bin", "zz", "pp"), part)))
        light_apart, plan = (None, None) if landing is None else landing
        state = run.struct("State", NB=car.NB, S=S, A=A, row=split.slots, wholes=len(split.full_patches), lands=None if plan is None else plan.row,
                           flat=incident.flat if len(incident.flat) else None, full=None if incident.full is None else incident.full.values, apart=light_apart, moments=incident.moments)
        sums = torch.empty((many, self.side), dtype=torch.float32, device=car.device)
        run.received(sums.numel(), light, sums)
        if patches is None:
            incident.received += sums.sum(1)
        else:
            incident.received.index_add_(0, patches, sums.sum(1))
        if flat and len(incident.flat):
            run.flat(many * S * S, light, state)
        if incident.moments is not None or incident.full is not None or landing is not None:
            run.lay(many * self.cells, light, state)
