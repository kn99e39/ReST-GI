"""Source light that reaches a surface through delta events, kept at the resolution of its rays.

The first-hit camera (coflo.rendering.transport_camera) continues a path at a delta event: an ideal mirror, a smooth
dielectric boundary, a lobe narrower than a direction bin of the carrier. The light of a source takes the same events
on its way to a surface: the caustic under a glass sphere, the light a mirror throws on a wall. An outgoing state
holds such light at the resolution of the carrier's lattices, which blurs it. DeltaChains keeps it apart from the
states, as what it is, direct light of the source seen through delta events:

  source -> chain surface -> .. -> chain surface -> y          y: the first surface that is not a chain surface

Chain surfaces are the surfaces at which the first-hit camera continues a path (``chain_surfaces``): the same set on
both sides, so that every path has one owner (n counts the scattering events off the chain surfaces):

  n = 1  the camera (LOW)   next-event estimate at y for light that comes straight from the source, plus the records
                            of this module for light that comes through a chain
  n > 1  the states         their source incidence leaves the chain surfaces out, and the response to a chain's
                            arrival at y enters through its projection on the incident lattice (``incident``)

(coflo.transport.compose, ``chains=``).

How the records are made. Start points on the chain surfaces take the source's light by the next-event estimate of
the camera (coflo.physical.emission.direct_light: area emitters, spots, environment), patches in proportion to the
flux they receive. From there the scene's own response carries the flux along (importance mode; the boundary of a
dielectric object on both sides) in one recorded loop until it arrives at y. Nothing here is learned and no indirect
light is followed: a path ends at its first event off the chain surfaces.

How they are read. The arrivals on a patch are a density over its (u, v): sums on a fine grid of hat functions, from
which a pyramid of coarser grids follows exactly; the detail of each finer grid is kept where it stands out of its
sampling noise (``_smooth``), so that sharp caustics stay sharp and faint light is smooth. A read point takes the
irradiance bilinearly and a direction of arrival drawn from the arrivals of its cell, and applies the physical
response at the point (``look_up``, inside the camera's kernel).

The records belong to one set of poses: after an edit they are traced again, or, with ``stand``, those alone that a shape that moves can change
(coflo.transport.standing_chains). Who follows the rays depends on the scene. A scene that kernels of
this package can trace (coflo.physical.scene_kernel: its ``supported`` is the gate) is walked by one of them (delta_chains.cu, ``walk``): start point,
the light of the sources there and the events of the chain in one launch that is compiled once, the carrier's address of the arrivals in a second. The caller
makes the KernelScene and hands it over (``scene``), so that the camera, the chains and the source state of a renderer share one. Any other scene, and
one whose adapter lists spots or is not known to the kernels (smooth or absorbing glass among them), is walked by Mitsuba in a kernel that Dr.Jit records at every trace (``_pass``),
with the scene's own plugins. The two draw the same start points; they differ in the maps from numbers to directions, not in what they estimate
(tests/test_coflo_light_kernels.py). Everything after the walk is done by kernels in CUDA C++ (delta_chains.cu) whose sizes follow from the number of
start points, which never changes, but for the address of the arrivals, which runs over the arrivals alone. Two numbers are read back for it: how many
start points arrived, and how many of them the kernels left to the carrier's charts for their address (none in a scene whose surfaces off the chain
are meshes in atlas charts with tables and rectangles).
"""

import math
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from ..geometry.hit_address import hit_address
from ..geometry.mesh_address import mesh_address
from ..physical.carrier_address import carrier_address
from ..physical.carrier_points import carrier_points
from ..physical.cuda_kernel import GROUP, Program, on_host, upload
from ..physical.emission import direct_light
from ..physical.interop import array, rng, to_dr3
from ..physical.ray_kernel import ray_kernel
from ..physical.response_sampling import scene_lobes
from ..physical.scene_kernel import ALL
from ..physical.tracing import absorption, among, dielectric_specs, facing
from .links import rest_poses
from .standing_chains import StandingChains

DT = torch.float64
PROBE = 1e-3                                        # the start point's ray leaves this far above the surface
FINEST, COARSEST = 7, 2                             # cells of a patch's grid: 2^level along u and v
PER_NODE = 32                                       # arrivals of a patch for each node of its finest grid, at least
PILOT = 64                                          # points a chain patch that tell how much light it receives
THROUGH = 8                                         # events that a chain may have more where there is glass: four walls
NODES = 7                                           # spatial nodes of an incident state along u and v
NOBODY = (1 << 63) - 1                              # a cell without an arrival


def chain_surfaces(adapter, carrier, min_lobe="bin"):
    """[len(specs)] bool: the surfaces at which the first-hit camera continues a path by the physical response:
    dielectric boundaries and lobes narrower than min_lobe (radians, or "bin": one direction bin of the carrier), an
    ideal mirror among them. Medium boundaries are not chain surfaces."""
    limit = 2 * math.pi / carrier.nphi if isinstance(min_lobe, str) else float(min_lobe)
    out = scene_lobes(adapter, carrier) < limit
    for s in dielectric_specs(adapter):
        out[s] = True
    return out


def _lattice(d):
    """Multipliers (32-bit fixed point) of the d-dimensional additive recurrence of low discrepancy built on the root
    of x^(d+1) = x + 1."""
    x = 2.
    for _ in range(64):
        x = (1 + x) ** (1 / (d + 1))
    return [int(math.fmod(x ** -(k + 1), 1.) * 2 ** 32) | 1 for k in range(d)]


def _nodes(level):
    """Nodes of a patch's grids up to this level."""
    return sum(((1 << l) + 1) ** 2 for l in range(COARSEST, level + 1))


def _cells(level):
    """Cells of a patch's grids up to this level, from one cell on."""
    return ((4 << 2 * level) - 1) // 3


class DeltaChains:
    def __init__(self, adapter, carrier, *, surfaces=None, min_lobe="bin", count=1 << 22, batch=1 << 22, events=8,
                 seed=0, picks=4, threshold=1.5, keep=1 << 20, scene=None, stand=False):
        """surfaces: [len(specs)] bool, the chain surfaces (default: chain_surfaces with min_lobe).
        count: start points in all; batch: of one kernel pass. events: the longest chain (an excursion through a
        dielectric object is one event). picks: directions of arrival kept a cell. threshold: how many standard
        deviations the detail of a finer grid must stand out to be kept in full (see _smooth). keep: start points,
        about, whose arrivals stay as records for the projection on a state's lattice (``_keep``); the maps take the
        arrivals of all. The adapter's scene must stand at the carrier's poses.
        scene: the caller's coflo.physical.scene_kernel.KernelScene of this adapter and carrier, where the scene is one that kernels can trace
        (scene_kernel.supported): the chains are then walked by a kernel of this module (see the module text, ``on_kernels``). It is an attribute and may
        be set later. trace() brings it to the carrier's poses (KernelScene.follow).
        stand: with a scene for kernels, what the chains bring past the shapes that stand is kept, and a trace follows those start points again whose light
        meets a shape that moves (coflo.transport.standing_chains). The start points are then dealt out by what the sources bring past the shapes that stand,
        and ``received`` is not asked for."""
        if scene is not None and (scene.adapter is not adapter or scene.carrier is not carrier):
            raise ValueError("the kernel scene belongs to another adapter or carrier")
        self.adapter, self.carrier, self.min_lobe, self.scene = adapter, carrier, min_lobe, scene
        self.surfaces = chain_surfaces(adapter, carrier, min_lobe) if surfaces is None else surfaces.bool()
        self.count, self.batch, self.events, self.seed = int(count), int(batch), int(events), int(seed)
        self.picks, self.threshold, self.keep = int(picks), float(threshold), int(keep)
        self.diel = [s for s in dielectric_specs(adapter) if bool(self.surfaces[s])]
        self.unread = self.surfaces[carrier.patch_surface]                          # [NP]: patches on chain surfaces, where a first-hit reader reads no state
        self.patches = torch.nonzero(self.unread)[:, 0]
        self.specs = tuple(torch.nonzero(self.surfaces)[:, 0].tolist())
        self.address = carrier_address(carrier)
        self.reader = None                                      # an event, or None: when who reads the maps in another stream has done so
        self.revision, self._kept, self._maps, self._lands, self.tables = None, None, None, None, None       # tables: what a camera reads, of the last trace (None: it left nothing)
        self.standing = StandingChains(self) if stand else None
        self._shifts, self._masks, self._asked, self._steps = {}, {}, (None, True), {}
        if not self.empty:
            self.program = Program(Path(__file__).with_suffix(".cu"))
            self.points = carrier_points(carrier, self.patches)                     # None: charts of mesh surfaces among them
            self._patch_surface = carrier.patch_surface.to(torch.int32).contiguous()
            self._surface = self._patch_surface[self.patches].contiguous()
            self._chain = self.surfaces.to(carrier.device).contiguous()
            self.surface = mi.UInt32(mi.Int32(self._surface))
            self.table = mi.UInt32(mi.Int32(torch.cat((self.surfaces, self.surfaces.new_zeros(1))).to(torch.int32)))
            self.opaque = bool(self.surfaces.sum() > len(self.diel))                # chain surfaces that are no dielectric boundaries
            self.areas = carrier.patch_area[self.patches].to(DT)
            self.charts = self._charts()

    def __len__(self):
        return self.arrivals

    @property
    def arrivals(self):
        """The number of start points whose light arrived somewhere."""
        self.settle()
        return 0 if self._kept is None else int(self._number.sum())

    @property
    def records(self):
        """The kept arrivals (``keep``) as tensors by name: patch, bin, events, q [n, 4], flux [n, 3]; None before a trace."""
        if self._kept is None:
            return None
        self.settle()
        if self._records is None:
            rows = torch.nonzero(self._kept["patch"] < self.carrier.NP)[:, 0]
            self._records = dict({k: self._kept[k][rows] for k in ("patch", "bin", "events", "flux")}, q=self._kept["place"][rows])
        return self._records

    def covers(self, patches):
        """Whether all these patches ([NP] bool) are on chain surfaces."""
        if patches is not self._asked[0]:
            self._asked = patches, not bool((patches & ~self.unread).any())
        return self._asked[1]

    def patches_of(self, specs):
        """[NP] bool: the patches of these surfaces (a tuple of their numbers)."""
        if specs not in self._masks:
            self._masks[specs] = torch.isin(self.carrier.patch_surface, torch.tensor(specs, device=self.carrier.device))
        return self._masks[specs]

    @property
    def empty(self):
        """True where the scene has no chain surface: there is nothing to trace or to read."""
        return len(self.patches) == 0

    @property
    def on_kernels(self):
        """Whether the chains are walked by this module's kernel on the caller's kernel scene (``scene``). They are where there is one, the adapter lists no
        spots (the kernels know the emitters of the Mitsuba scene, which the adapter's spots replace). Else Mitsuba walks them. (A glass object of a scene that the kernels take is of rough glass: its
        boundary is a chain surface like a narrow lobe, each passage an event of its own, for which a chain has THROUGH events more.)"""
        return self.scene is not None and not len(self.adapter.spots)

    # ------------------------------------------------------------------------------------------------ tracing
    def _numbers(self, row, index, dims, seed):
        """Inside a kernel: ``dims`` low-discrepancy numbers in [0, 1) a start point: point ``index`` of the chain patch
        ``row`` in an additive recurrence, shifted at random per patch."""
        shift = mi.UInt32(mi.Int32(self._shift(dims, seed)))
        return [dr.minimum(mi.Float(index * step + dr.gather(mi.UInt32, shift, row * dims + j)) * 2 ** -32, 1 - 2 ** -24)
                for j, step in enumerate(_lattice(dims))]

    def _shift(self, dims, seed):
        """[chain patches x dims] int32: the shifts of the patches' numbers, 32 bits each, for a seed; the last one of every ``dims`` is kept."""
        if (dims, seed) not in self._shifts:
            gen = torch.Generator(device=self.patches.device).manual_seed(int(seed))
            shift = torch.randint(-(1 << 31), 1 << 31, (len(self.patches) * dims,), device=self.patches.device, generator=gen, dtype=torch.long)
            self._shifts = {**{k: v for k, v in self._shifts.items() if k[0] != dims}, (dims, seed): shift.to(torch.int32)}
        return self._shifts[dims, seed]

    def _pieces(self):
        """The triangles that the chain patches consist of, for start points that are even in area without a chart's map: None, or the kernel's Pieces
        (delta_chains.cu). None where a chain patch is not on a mesh whose chart keeps its pieces patch by patch."""
        if not hasattr(self, "_piece_tables"):
            car, dev, parts = self.carrier, self.carrier.device, []
            surface, local = car.patch_surface[self.patches], self.patches - torch.tensor(car.face_base, device=dev)[car.patch_face[self.patches]]
            able = all(i in car._charts and getattr(car._charts[i][0], "b_piece", None) is not None and hasattr(car._charts[i][0], "t_lift") for i in torch.unique(surface).tolist())
            for i in torch.unique(surface).tolist() if able else ():
                chart, rows = car._charts[i][0], torch.nonzero(surface == i)[:, 0]
                g, back = local[rows] % chart.G, local[rows] >= chart.G
                count = chart.p_cnt[g]
                of = torch.repeat_interleave(torch.arange(len(rows), device=dev), count)                 # the chain patch (among ``rows``) of every piece
                piece = chart.p_off[g][of] + torch.arange(len(of), device=dev) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
                corners = chart.t_lift[piece]
                area = .5 * torch.linalg.norm(torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), dim=-1)
                parts.append((rows[of], corners, torch.where(back[of][:, None], -chart.t_geo[piece], chart.t_geo[piece]), area))
            self._piece_tables = None
            if able and parts:
                row, corners, normal, area = (torch.cat(x) for x in zip(*parts))
                order = torch.argsort(row, stable=True)
                row, corners, normal, area = row[order], corners[order], normal[order], area[order]
                count = torch.bincount(row, minlength=len(self.patches))
                first = torch.cumsum(count, 0) - count
                whole = torch.zeros(len(self.patches), dtype=DT, device=dev).index_add_(0, row, area)
                area = torch.where(whole[row] > 0, area, torch.ones_like(area))                           # a patch without area: its pieces alike
                whole = torch.zeros(len(self.patches), dtype=DT, device=dev).index_add_(0, row, area)
                run = torch.cumsum(area, 0)
                end = (run - (run - area)[first][row]) / whole[row]
                last = first + count - 1
                end[last[count > 0]] = 1.                                                               # the last piece of a patch ends where the patch does
                if bool((count > 0).all()):
                    ints = lambda x: x.to(torch.int32).contiguous()
                    self._piece_surfaces = torch.unique(surface).tolist()
                    self._piece_tables = self.program.struct("Pieces", first=ints(first), last=ints(last), surface=ints(surface), end=end.float().contiguous(), corners=corners.float().contiguous(),
                                                             normal=normal.float().contiguous(), pose=None)
        return self._piece_tables

    def _placed(self):
        """_pieces() at the carrier's present poses."""
        pieces, car = self._pieces(), self.carrier
        if pieces is not None and getattr(self, "_piece_poses", None) != car.pose_revision:
            pieces.set(pose=rest_poses(car)[:, :3].float().contiguous())           # of all surfaces at once, as the links have them (one by one: 4 ms an edit in the Dining Room)
            self._piece_poses = car.pose_revision
        return pieces

    def _on_pieces(self, row, u, v):
        """World point and normal ([n, 3] each) of start points that are even in area on the chain patches ``row`` (int32), from the numbers u, v."""
        pieces, car = self._placed(), self.carrier
        point, normal = (torch.empty((len(row), 3), dtype=torch.float32, device=car.device) for _ in range(2))
        self.program.starts(len(row), pieces, row.contiguous(), u.contiguous(), v.contiguous(), point, normal)
        return point, normal

    def _points(self, row, u, v):
        """Inside a kernel: world point and normal at (chain patch ``row``, u, v), and the area density of the chart there
        (1. where it is uniform). On mesh surfaces whose charts keep their pieces the points are even in area by the triangles themselves (_on_pieces),
        not the chart's point at (u, v): the chart's map costs some dozens of tensor operations a surface, and nothing here needs it."""
        if self.points is not None:
            return (*self.points(row, u, v), 1.)
        dr.eval(row, u, v)                                      # charts of mesh surfaces: in torch
        if self._pieces() is not None:
            p, n = self._on_pieces(mi.Int32(row).torch(), u.torch(), v.torch())
            return to_dr3(p, mi.Point3f), to_dr3(n), 1.
        p, n, density = self._by_charts(mi.Int32(row).torch(), u.torch(), v.torch())
        return to_dr3(p, mi.Point3f), to_dr3(n), _float(density)

    def _by_charts(self, row, u, v):
        """World point, normal ([n, 3] each) and the chart's area density [n] at (chain patch ``row``, u, v), tensors, by the carrier's own charts."""
        patch = self.patches[row.long()]
        q = torch.full((len(patch), 4), .5, dtype=DT, device=patch.device)
        q[:, 0], q[:, 1] = u, v
        p, n, _ = self.carrier.rays(patch, torch.zeros_like(patch), q)
        return p, n, self.carrier.chart_density(patch, q)

    def _pilot(self, seed, rows=None, kinds=ALL):
        """[chain patches] the light that arrives on them from the sources, asked at PILOT points each: a mean irradiance. On kernels: rows (int32): of these
        chain patches alone; kinds: past the shapes of these kinds (scene_kernel.STANDING ..)."""
        if self.on_kernels:
            return self._piloted(seed, rows, kinds)
        lane = dr.arange(mi.UInt32, len(self.patches) * PILOT)
        row = lane // PILOT
        x = self._numbers(row, lane - row * PILOT, 4, seed)
        p, n, density = self._points(row, x[0], x[1])
        si, own = self._probe(p, n, row)
        gen = rng(len(self.patches) * PILOT, seed + 1)
        sample = None if self.adapter.spots else mi.Point2f(x[2], x[3])
        wl, value, lit = direct_light(self.adapter, si, gen, own, sample=sample)
        return dr.select(lit, dr.sum(value) * dr.maximum(dr.dot(si.n, wl), 0.) * density, 0.).torch().view(-1, PILOT).mean(1)

    def _allocate(self, seed, received):
        """``count`` start points for the chain patches: nine tenths by the flux the patch receives from the sources, one tenth by its area, so
        that a patch the pilot missed is still sampled. Returns the number of each patch's first one and the area that one stands for."""
        return self._dealt(self._pilot(seed).to(DT) * self.areas if received is None else received[self.patches].to(DT), self.areas, self.count)

    @staticmethod
    def _dealt(power, area, count):
        """``count`` start points dealt out over chain patches that receive the flux ``power`` and have these areas (_allocate)."""
        P, total, even = len(area), power.sum(), area / area.sum()
        share = .9 * torch.where(total > 0, power / total.clamp_min(1e-300), even) + .1 * even
        least = min(16, count // P)
        ends = torch.round(torch.cumsum(share, 0) * (count - least * P)).long() + least * torch.arange(1, P + 1, device=area.device)
        number = torch.diff(ends, prepend=ends.new_zeros(1))                        # (the last end is ``count``: the shares sum to one)
        return (ends - number).to(torch.int32), (area / number.clamp_min(1)).float()

    def _rows(self, first):
        """[count] int32: the chain patch of every start point, from the number of each patch's first one."""
        row = torch.empty(self.count, dtype=torch.int32, device=first.device)
        self.program.owners(self.count, first, len(self.patches), row)
        return row

    def _probe(self, p, n, row):
        """The scene's own surface interaction at points of the chain patches ``row``, seen from the patch's side, and
        whether the ray from just above the point met that surface."""
        a = self.adapter
        ray = mi.Ray3f(mi.Point3f(p + n * PROBE), mi.Vector3f(-n))
        ray.maxt = 2 * PROBE
        si = a.scene.ray_intersect(ray)
        index = a.shape_index(si)
        si = facing(a, si, index, ray.d)
        own = si.is_valid() & dr.eq(index, dr.gather(mi.UInt32, self.surface, row))
        return si, own

    def trace(self, seed=None, received=None, wait=True):
        """Trace the chains at the current poses and make the maps. received: [NP] the flux that every patch receives from the sources, where the
        caller knows it (DirectSource.add); else a pilot asks. wait=False: chains that are kept (``stand``) do not wait for how many start points were walked again; ``settle`` has to be asked
        before the maps are read, ``incident`` asks it. Returns self."""
        seed = self.seed if seed is None else int(seed)
        self.revision, self._kept, self._records, self._maps, self._lands, self.tables = self.carrier.pose_revision, None, None, None, None, None
        if self.empty:
            return self
        if self.standing is not None and self.standing.trace(seed):
            if wait:
                self.settle()
            return self
        first, weight = self._allocate(seed * 1000003 + 17, None if self.on_kernels else received)       # (a pilot takes a tenth of a millisecond there, and the source state may leave these patches out)
        # a pass of its own for the few points beyond a batch would cost what a full one does
        size = -(-self.count // max(1, round(self.count / self.batch)))
        if self.on_kernels:
            rec = self._walk(first, weight, size, seed)
        else:
            row = self._rows(first)
            parts = [self._pass(row[c0:c0 + size], c0, first, weight, seed) for c0 in range(0, self.count, size)]
            rec = {k: torch.cat([p[k] for p in parts]) if len(parts) > 1 else parts[0][k] for k in parts[0]}
            del parts, row
        arrivals = self.program.struct("Arrivals", NP=self.carrier.NP, **rec, at=None, gone=None, stood=0, now=0)
        self._number = torch.zeros(self.carrier.NP, dtype=torch.int32, device=self.carrier.device)
        self.program.tally(self.count, rec["patch"], self.carrier.NP, self._number)
        self._hold(*self._reconstruct(arrivals, self.count, self._number, seed))
        self._keep(arrivals)
        return self

    def settle(self):
        """Makes sure that the last trace(wait=False) missed nothing."""
        if self.standing is not None:
            self.standing.settle()

    def _hold(self, level, guide, light, way, onto):
        """The maps and the states' part (_reconstruct) as those of the present poses."""
        self.level, self._onto = level, onto
        self.tables = dict(zip(("has", "offset", "cells", "n"), guide), irradiance=light, way=way)          # what look_up reads
        self._maps = None                                                                                 # (.. in a kernel that Dr.Jit records: made when one asks)

    def _starts(self, row, offset, first, weight, seed):
        """Inside the kernel: start points (point, normal), the area each stands for and the numbers of its light point
        and of its first event. row: chain patch of every lane; offset: number of the first lane; first, weight: of _allocate."""
        k, lane = mi.UInt32(array(mi.Int32, row)), dr.arange(mi.UInt32, len(row))
        x = self._numbers(k, lane + dr.opaque(mi.UInt32, offset) - dr.gather(mi.UInt32, mi.UInt32(array(mi.Int32, first)), k), 7, seed)
        p, n, density = self._points(k, x[0], x[1])
        return (p, n, dr.gather(mi.Float, array(mi.Float, weight), k) * density, dr.gather(mi.UInt32, self.surface, k), mi.Point2f(x[2], x[3]),
                mi.Point3f(x[4], x[5], x[6]))

    def _pass(self, row, offset, first, weight, seed):
        a, car = self.adapter, self.carrier
        lanes = len(row)
        p, n, weight, start, pick_light, pick_event = self._starts(row, offset, first, weight, seed * 1000003 + 29)
        o, d = mi.Point3f(p + n * PROBE), mi.Vector3f(-n)
        gen = rng(lanes, seed * 15485863 + offset + 7)
        table, lane = self.table, dr.arange(mi.UInt32, lanes)
        ctx = mi.BSDFContext(mi.TransportMode.Importance)
        mesh = any(s.kind == "mesh" for s in car.specs)
        # one row a lane; a lane that arrives nowhere keeps the patch NP and no flux
        out = {k: dr.empty(mi.Int32, lanes) for k in ("bin",) + (("surface", "prim") if mesh else ())}
        out.update(patch=dr.full(mi.Int32, car.NP, lanes), events=dr.zeros(mi.Int32, lanes))
        out.update({k: dr.empty(mi.Float, lanes) for k in ("wx", "wy", "wz", "u", "v", "zz", "pp") + (("px", "py", "pz") if mesh else ())})
        out.update({k: dr.zeros(mi.Float, lanes) for k in ("fr", "fg", "fb")})
        dr.eval(o, d, weight, start, pick_light, pick_event, gen, table, *out.values())
        flux, active, step, events = mi.Color3f(weight), mi.Bool(True), mi.UInt32(0), mi.UInt32(0)
        limit = self.events + (max(self._inside(), 2) if self.diel else 0) + 1
        # recorded once whatever the number of events, also where a scene's own code has switched loop recording off
        # (the responses called here are plugins of the scene or recorded closures; none leaves the kernel)
        with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
            loop = mi.Loop("delta chains", lambda: (o, d, flux, active, step, events, gen.state))
            while loop(active):
                opening = dr.eq(step, 0)
                ray = mi.Ray3f(o, d)
                ray.maxt = dr.select(opening, 2 * PROBE, dr.largest(mi.Float))
                si = a.scene.ray_intersect(ray, active)
                hit = active & si.is_valid()
                hit &= dr.eq(si.emitter(a.scene, hit), None)
                index = a.shape_index(si)
                si = facing(a, si, index, d)
                # the source's light at the start point
                wl, value, lit = direct_light(a, si, gen, hit & opening & dr.eq(index, start), sample=None if a.spots else pick_light)
                toward = dr.select(opening, wl, -d)
                flux = mi.Color3f(dr.select(opening, flux * value * dr.maximum(dr.dot(si.n, wl), 0.), flux))
                hit &= ~opening | lit
                si.wi = dr.select(hit, si.to_local(toward), mi.Vector3f(0, 0, 1))
                chain = hit & (index < len(a.specs)) & dr.neq(dr.gather(mi.UInt32, table, dr.minimum(index, len(a.specs)), hit), 0)
                outside = si.wi.z > 1e-6
                glass = chain & among(index, self.diel) if self.diel else mi.Bool(False)
                if self.diel:
                    sigma = absorption(a, index)
                    if sigma is not None:                               # the way inside an absorbing object
                        flux = mi.Color3f(dr.select(glass & ~outside, flux * dr.exp(-sigma * si.t), flux))
                # arrival at the first surface off the chain; on a mesh surface the kernel has no address: patch -1
                end = hit & ~chain & outside & (index < len(a.specs)) & ~opening & dr.all(dr.isfinite(flux))
                known, patch_, bin_, q = self.address(index, si.p, toward, end)
                store = dict(patch=dr.select(known, mi.Int32(patch_), -1), bin=mi.Int32(bin_), events=mi.Int32(events), wx=toward.x, wy=toward.y, wz=toward.z,
                             u=mi.Float(q[0]), v=mi.Float(q[1]), zz=mi.Float(q[2]), pp=mi.Float(q[3]), fr=flux[0], fg=flux[1], fb=flux[2])
                if mesh:
                    store.update(surface=mi.Int32(index), prim=mi.Int32(si.prim_index), px=si.p.x, py=si.p.y, pz=si.p.z)
                for k, v in store.items():
                    dr.scatter(out[k], v, lane, end)
                # the next event of the chain
                u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
                u1 = dr.select(opening, pick_event.x, u1)
                u2 = mi.Point2f(dr.select(opening, pick_event.y, u2.x), dr.select(opening, pick_event.z, u2.y))
                go = chain & (outside | glass) & (~outside | (events < self.events))
                wo, w, ok = mi.Vector3f(0, 0, 1), mi.Color3f(0.), mi.Bool(False)
                if self.opaque:
                    on = go & ~glass
                    wo, _, w, ok = a.bind(si, on).sample(dr.select(on, si.wi, mi.Vector3f(0, 0, 1)), u1, u2, on, importance=True)
                    ok &= on
                if self.diel:
                    bs, wg = si.bsdf().sample(ctx, si, u1, u2, go & glass)
                    wo, w = dr.select(glass, bs.wo, wo), dr.select(glass, mi.Color3f(wg), w)
                    ok |= go & glass & (bs.pdf > 0)
                nxt = si.spawn_ray(si.to_world(wo))
                flux = mi.Color3f(dr.select(ok, flux * w, flux))
                events = events + dr.select(go & outside, mi.UInt32(1), mi.UInt32(0))
                step = step + 1
                active = ok & dr.all(dr.isfinite(flux)) & (dr.max(flux) > 0) & (step < limit)
                o, d = mi.Point3f(nxt.o), mi.Vector3f(nxt.d)
        dr.eval(*out.values())
        rec = {k: v.torch() for k, v in out.items()}
        if mesh:
            rows = torch.nonzero(rec["patch"] < 0)[:, 0]
            if len(rows):
                f = lambda *ks: torch.stack([rec[k][rows] for k in ks], -1).to(DT)
                b, k, q, _ = car.address(rec["surface"][rows].long(), f("px", "py", "pz"), f("wx", "wy", "wz"), rec["prim"][rows].long())
                rec["patch"][rows], rec["bin"][rows] = b.to(torch.int32), k.to(torch.int32)
                for j, name in enumerate(("u", "v", "zz", "pp")):
                    rec[name][rows] = q[:, j].float()
        return dict({k: rec[k] for k in ("patch", "bin", "events", "u", "v", "zz", "pp", "wx", "wy", "wz")}, red=rec["fr"], green=rec["fg"], blue=rec["fb"])

    # ------------------------------------------------------------------------------------------------ the walk on a kernel scene
    def _blank(self, name):
        """A structure of the program with nothing in it, for a kernel that is told not to read it."""
        return self.program.struct(name, **{k: None if m.pointer else 0 for k, m in self.program.structs[name].members.items()})

    def _course(self, dims, shifts, **more):
        """The kernels' Walk: what a start point is made from (its ``dims`` numbers, with the patches' shifts of the seed ``shifts``; the surfaces of the chain
        patches; which surfaces are chain surfaces), and ``more`` of its members."""
        if dims not in self._steps:
            self._steps[dims] = upload(np.array(_lattice(dims), dtype=np.uint32).view(np.int32), torch.int32)
        members = dict(first=None, area=None, rows=None, surface=self._surface, step=self._steps[dims], shift=self._shift(dims, shifts), chain=self._chain, point=None, normal=None,
                       density=None, list=None, listed=None, patches=len(self.patches), dims=dims, offset=0, events=0, kinds=ALL, seed=0)
        return self.program.struct("Walk", **dict(members, **more))

    def _given(self, row, index, dims, seed):
        """Start points by the carrier's own charts (_points), for a walk whose chain patches are not held as pieces: the members point, normal ([n, 3]) and
        density ([n], or None for 1) of its Walk. row, index: Dr.Jit, the chain patch of every lane and its number among the start points of that patch."""
        x = self._numbers(row, index, dims, seed)
        if self.points is not None:                             # the carrier's points of flat and round surfaces, a recorded kernel
            three = lambda v: torch.stack([v[k].torch() for k in range(3)], -1).contiguous()
            p, n = self.points(row, x[0], x[1])
            return dict(point=three(p), normal=three(n), density=None)
        dr.eval(row, x[0], x[1])                                # charts of mesh surfaces: in torch, and the tensors go to the walk as they are
        p, n, density = self._by_charts(mi.Int32(row).torch(), x[0].torch(), x[1].torch())
        return dict(point=p.float().contiguous(), normal=n.float().contiguous(), density=density.float().contiguous())

    def _piloted(self, seed, rows, kinds):
        """_pilot on the kernel scene (delta_chains.cu, ``pilot``)."""
        n, run, scene = (len(self.patches) if rows is None else len(rows)) * PILOT, self.program, self.scene
        scene.follow()
        course, pieces = self._course(4, seed, rows=rows, patches=n // PILOT, kinds=kinds), self._placed()
        if pieces is None:
            lane = dr.arange(mi.UInt32, n)
            course.set(**self._given(lane // PILOT, lane - lane // PILOT * PILOT, 4, seed))
        light = torch.empty(n, dtype=torch.float32, device=self.carrier.device)
        ray_kernel(run, "pilot")(n, scene.given(run), self._blank("Pieces") if pieces is None else pieces, course, PILOT, light)
        return light.view(-1, PILOT).mean(1)

    def _hits(self):
        """The addresses of hits for the kernels (coflo.geometry.hit_address), or nothing where the carrier has no charts with tables: the arrivals then wait for theirs."""
        return self._blank("HitCharts") if mesh_address(self.carrier) is None else hit_address(self.scene, self.carrier).given_to(self.program)

    def _way(self, seed, **more):
        """The Walk of a trace with this seed."""
        return self._course(7, seed * 1000003 + 29, events=self.events + (THROUGH if self.diel else 0), seed=(seed * 15485863 + 7) & 0xffffffff, **more)

    def _walk(self, first, weight, size, seed, rows=None, kinds=ALL, ways=None):
        """The pass on the kernel scene (delta_chains.cu, ``walk``), ``size`` start points a launch: the arrivals of all start points as tensors by name, as
        _pass returns those of a batch. An arrival has its address from the hit (coflo.geometry.hit_address). Where these tables do not answer it gets it in a launch of its own (``settle``), by the carrier's tables for
        kernels (coflo.geometry.mesh_address: meshes with atlas charts, rectangles), those of one triangle side by side; what is left goes to the carrier (_settle).
        rows (int32): the chain patches that first and weight speak of (None: all); kinds: the shapes that the rays ask; ways: a structure Ways, where the ways of the light are left."""
        car, run, dev, scene = self.carrier, self.program, self.carrier.device, self.scene
        scene.follow()
        rec = {k: torch.empty(self.count, dtype=torch.int32 if k in ("patch", "bin", "events") else torch.float32, device=dev)
               for k in ("patch", "bin", "events", "u", "v", "zz", "pp", "wx", "wy", "wz", "red", "green", "blue")}
        left, fast, pieces = torch.zeros(1, dtype=torch.int32, device=dev), mesh_address(car), self._placed()
        course = self._way(seed, first=first, area=weight, rows=rows, patches=len(first), kinds=kinds)
        row, walk = None if pieces is not None else self._rows(first), ray_kernel(run, "walk")
        for c0 in range(0, self.count, size):
            n = min(size, self.count - c0)
            if pieces is None:
                k = mi.UInt32(array(mi.Int32, row[c0:c0 + n]))
                index = dr.arange(mi.UInt32, n) + dr.opaque(mi.UInt32, c0) - dr.gather(mi.UInt32, mi.UInt32(array(mi.Int32, first)), k)
                course.set(**self._given(k, index, 7, seed * 1000003 + 29))
            walk(n, scene.given(run), self._hits(), self._blank("Pieces") if pieces is None else pieces, course.set(offset=c0), self._blank("Ways") if ways is None else ways,
                 run.struct("Ends", NP=car.NP, left=left, at=None, **{k: v[c0:c0 + n] for k, v in rec.items()}))
        rows = torch.nonzero(rec["patch"] == -1)[:, 0]                          # the arrivals (their number waits for the device)
        if fast is not None and len(rows):
            rows = rows[torch.argsort((rec["bin"][rows].long() << 32) | rec["pp"][rows].view(torch.int32).long())]
            run.settle(len(rows), fast.given_to(run), rows, run.struct("Ends", NP=car.NP, left=left, at=None, **rec))
        if len(rows) and (fast is None or int(left)):                           # (.. and so does this one)
            self._settle(rec)
        return rec

    def _settle(self, rec):
        """The arrivals that the kernels left without an address (patch -1; the surface, its triangle and the point stand in the places of the address, see
        ``arrive`` in delta_chains.cu): addressed by the carrier, as the recorded pass has them addressed."""
        rows = torch.nonzero(rec["patch"] < 0)[:, 0]
        if len(rows):
            f = lambda *ks: torch.stack([rec[k][rows] for k in ks], -1).to(DT)
            b, k, q, _ = self.carrier.address(rec["bin"][rows].long(), f("u", "v", "zz"), f("wx", "wy", "wz"), rec["pp"][rows].view(torch.int32).long())
            rec["patch"][rows], rec["bin"][rows] = b.to(torch.int32), k.to(torch.int32)
            for j, name in enumerate(("u", "v", "zz", "pp")):
                rec[name][rows] = q[:, j].float()

    def _keep(self, arrivals):
        """The arrivals kept as records (``keep``): those of every k-th start point, with k times their flux. The start
        points of a patch follow each other in their sequence, so what is left is spread over the patch as evenly."""
        k, dev = max(1, round(self.count / self.keep)), self.carrier.device
        n = -(-self.count // k)
        self._kept = dict({c: torch.empty(n, dtype=torch.int32, device=dev) for c in ("patch", "bin", "events")},
                          place=torch.empty((n, 4), dtype=torch.float32, device=dev), flux=torch.empty((n, 3), dtype=torch.float32, device=dev))
        self.program.thin(n, arrivals, k, self.program.struct("Records", **self._kept))

    def _inside(self):
        many = getattr(self.adapter, "dielectrics", None)
        return int((many[0] if many else self.adapter.dielectric).get("max_internal", 32))

    # ------------------------------------------------------------------------------------------------ maps
    def _charts(self):
        """What the grids are on the patches, whatever the pose (Charts): 1 / area behind the nodes along u, and how far the line through the outer
        two nodes is continued to the edge: from the centroid of the edge node's hat, a third of a cell in on a uniform chart."""
        car, along, edge = self.carrier, [], []
        for level in range(COARSEST, FINEST + 1):
            n = 1 << level
            axis = torch.full((n + 1,), 1 / n, dtype=DT, device=car.device)
            axis[0] *= .5
            axis[-1] *= .5
            mass, centre = car.node_mass(n + 1), car.node_centroid(n + 1)
            u = car.patch_area[:, None] * (axis[None] if mass is None else mass)
            along.append(torch.where(u > 0, 1 / u.clamp_min(1e-300), torch.zeros_like(u)))
            if centre is None:
                edge.append(torch.full((car.NP, 2), .5, dtype=DT, device=car.device))          # (1/3) / (1 - 1/3)
            else:
                edge.append(torch.stack((centre[:, 0] / (centre[:, 1] - centre[:, 0]).clamp_min(1e-6),
                                         (1 - centre[:, -1]) / (centre[:, -1] - centre[:, -2]).clamp_min(1e-6)), 1).clamp(0, 1))
        return self.program.struct("Charts", along=torch.cat(along, 1).float().contiguous(), edge=torch.stack(edge, 1).float().contiguous())

    def _reconstruct(self, arrivals, rows, number, seed, some=None, room=None, stood=None):
        """The maps of the arrivals (``rows`` rows of them; number [NP]: how many lie on every patch). A patch gets the finest grid (2^7 cells at most) that leaves PER_NODE
        arrivals a node on average: hat sums of the flux there (and of its squares, for the noise). The sums of all coarser grids follow
        exactly, so every grid gives an unbiased irradiance at its own resolution. From coarse to fine, the difference between a
        grid's irradiance and the interpolated coarser one is its detail; it is kept with the weight
        1 - (threshold x sigma)^2 / detail^2 (not below 0), both squares averaged over the neighbouring nodes, sigma the
        standard deviation of the grid's irradiance by the arrivals it rests on: detail that does not stand out of the
        noise is left out.
        Beside it ``picks`` directions of arrival a cell. The arrivals are dealt to ``picks`` groups; the direction of a group in a
        cell is that of one of its arrivals there, drawn in proportion to their flux. A group without arrivals in a cell
        takes another group's direction, and a cell without any that of the next coarser cell that has some.
        some: the patches ([NP] bool) whose maps are made; the others keep those of ``stood``, a former answer, and the new ones are written behind them, into room for ``room`` rows.
        Returns the finest level of every patch (-1: no map), what a reader needs of it (guide in delta_chains.cu), irradiance and directions, and the states' part [2, NP, NODES^2, 3]."""
        dev, NP, run, m = self.carrier.device, self.carrier.NP, self.program, self.picks
        index = lambda *size: torch.empty(size, dtype=torch.int32, device=dev)
        real = lambda *size: torch.empty(size, dtype=torch.float32, device=dev)
        level, sizes = index(NP), index(2, NP)
        run.levels(NP, number, some, PER_NODE, level, sizes)
        # the buffers hold the most that so many arrivals can ask for: beyond the coarsest grid a level needs PER_NODE a cell
        nodes, cells = self._rooms(rows if room is None else room)
        (light, way), (kept_nodes, kept_cells) = (real(nodes, 3), real(cells, m, 3)) if stood is None else stood["room"], (0, 0) if stood is None else stood["sizes"]
        maps = run.struct("Maps", level=level, ends=torch.cumsum(sizes, 1, dtype=torch.int32), NP=NP, picks=m, sums=torch.zeros((nodes, 4), dtype=torch.float32, device=dev),
                          detail=real(nodes, 4), light=light[kept_nodes:], won=torch.full((cells, m), NOBODY, dtype=torch.long, device=dev), way=way[kept_cells:])
        onto = torch.zeros((2, NP, NODES ** 2, 3), dtype=DT, device=dev)
        run.lay(rows, arrivals, maps, NODES, int(seed) + 3, onto)
        run.pyramid(NP * GROUP, arrivals, maps, self.charts, self.threshold)
        guide, all_levels, states = index(4, NP), index(NP), real(2, NP, NODES ** 2, 3)
        run.guide(NP, maps, some, None if stood is None else stood["guide"], None if stood is None else stood["level"], kept_nodes, kept_cells, guide, all_levels)
        run.join(states.numel(), some, NP, NODES ** 2 * 3, onto, None if stood is None else stood["onto"], states)
        return all_levels, guide, light, way, states

    _grid_nodes, _grid_cells = staticmethod(_nodes), staticmethod(_cells)        # of a patch whose finest level this is

    def _rooms(self, arrivals):
        """The most nodes and cells that the grids of so many arrivals can have."""
        finer = range(COARSEST + 1, FINEST + 1)
        return tuple(int(f(COARSEST) * self.carrier.NP + arrivals * max(f(l) / (PER_NODE << 2 * l) for l in finer)) + 1 for f in (_nodes, _cells))

    # ------------------------------------------------------------------------------------------------ reads
    def look_up(self, patch, u, v, pick, active):
        """At read points inside a kernel (patch UInt32, chart coordinates, one random number): the irradiance of the
        chains' light (Color3f), a direction it arrives from (world, away from the surface) and the lanes that have
        any. The light scattered towards a direction w is irradiance x f(arrival, w), f the response without its
        cosine."""
        zero = (mi.Color3f(0.), mi.Vector3f(0, 0, 1), mi.Bool(False))
        if self.tables is None:
            return zero
        if self._maps is None:
            self._maps = {k: mi.UInt32(array(mi.Int32, x)) if x.dtype == torch.int32 else array(mi.Float, x) for k, x in self.tables.items()}
        M = self._maps
        has = active & dr.neq(dr.gather(mi.UInt32, M["has"], patch, active), 0)
        off, n = dr.gather(mi.UInt32, M["offset"], patch, has), dr.gather(mi.UInt32, M["n"], patch, has)
        x, y = mi.Float(u) * n, mi.Float(v) * n
        i, j = dr.minimum(mi.UInt32(x), dr.maximum(n, 1) - 1), dr.minimum(mi.UInt32(y), dr.maximum(n, 1) - 1)
        fx, fy = x - i, y - j
        at = off + i * (n + 1) + j
        node = lambda k: dr.gather(mi.Color3f, M["irradiance"], k, has)
        E = (1 - fx) * ((1 - fy) * node(at) + fy * node(at + 1)) + fx * ((1 - fy) * node(at + n + 1) + fy * node(at + n + 2))
        cell = (dr.gather(mi.UInt32, M["cells"], patch, has) + i * n + j) * self.picks + dr.minimum(mi.UInt32(pick * self.picks), self.picks - 1)
        return E, dr.normalize(dr.gather(mi.Vector3f, M["way"], cell, has)), has

    def incident(self, field, events=None, patches=None):
        """field (an incident state) += the projection of the arrivals on its lattice. events: chains of at most that
        many events; patches: [NP] bool, arrivals on these patches only. The flat patches of a split state take what all
        arrivals bring to their nodes, every other row is made from the records."""
        if self._kept is None:
            return field
        self.settle()
        split = getattr(field, "split", None)
        if split is not None and field.moments is None and field.nodes[0] == NODES and field.dtype == torch.float32 and events in (None, 1):
            onto = (self._onto[0] if events else self._onto.sum(0))[split.flat_patches]
            field.flat.add_(onto if patches is None else onto * patches[split.flat_patches][:, None, None])
            if patches is None and field.full is None and self.standing is not None and self.standing.bring(field, events or self.events):
                return field
            self._project(field, self._kept, events or self.events, patches)
            return field
        rec = self.records
        keep = torch.ones(len(rec["patch"]), dtype=torch.bool, device=rec["patch"].device)
        if events is not None:
            keep &= rec["events"] <= events
        if patches is not None:
            keep &= patches[rec["patch"].long()]
        rows = torch.nonzero(keep)[:, 0]
        for s in range(0, len(rows), 1 << 20):
            r = rows[s:s + (1 << 20)]
            field.add(rec["patch"][r].long(), rec["bin"][r].long(), rec["q"][r].to(DT), rec["flux"][r])
        return field

    def _project(self, field, kept, events, patches=None):
        """The records ``kept`` onto the full and the lobed patches of a split state."""
        split, records, full = field.split, self.program.struct("Records", **kept), None if field.full is None else field.full.values
        plans = self._landings(split, kept["patch"]) if field.held else []
        for k, plan in enumerate(plans or [None]):                                # the lobed patches some at a time: their light by direction takes 1.8 MB a patch
            if plan is None and full is None:
                break
            light = None if plan is None else torch.zeros((plan.count, self.carrier.NB * field.nodes[1] ** 2, field.nodes[0] ** 2, 3), dtype=torch.float32, device=field.values.device)
            self.program.project(len(kept["patch"]), records, self.carrier.NP, self.carrier.NB, *field.nodes, events, patches, split.slots, len(split.full_patches),
                                 None if k else full, None if plan is None else plan.row, light)
            if plan is not None:
                field.take((light, plan))

    def _landings(self, split, patch, most=256):
        """The Landings (coflo.transport.split_states) of the lobed patches that records with these patches arrive on, ``most`` patches each; those of the last trace's records are
        made once for a split."""
        if self._lands is None or self._lands[0] is not split or self._lands[2] is not patch:
            from .split_states import Landing
            arrived = torch.unique(patch)
            lobed = on_host(split.lobed_patches)
            takers = lobed[np.isin(lobed, arrived.cpu().numpy())]                 # (no chain ends on a chain surface)
            self._lands = split, [Landing(split, None, upload(takers[k:k + most], torch.long)) for k in range(0, len(takers), most)], patch
        return self._lands[1]

    def flux(self, events=None):
        """RGB flux [W] that arrives at the surfaces off the chains (events: through chains of at most that many; beyond one from the
        records alone)."""
        if self._kept is None:
            return torch.zeros(3, dtype=DT)
        if events in (None, 1):
            return (self._onto[0] if events else self._onto).to(DT).view(-1, 3).sum(0)
        return self.records["flux"][self.records["events"] <= events].to(DT).sum(0)


def _float(t):
    return mi.Float(t.to(torch.float32).contiguous())
