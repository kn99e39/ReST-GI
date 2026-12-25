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

The records belong to one set of poses: after an edit they are traced again.
"""

import math

import drjit as dr
import mitsuba as mi
import torch

from ..physical.carrier_address import carrier_address
from ..physical.carrier_points import carrier_points
from ..physical.emission import direct_light
from ..physical.interop import rng, to_dr3
from ..physical.response_sampling import scene_lobes
from ..physical.tracing import absorption, among, dielectric_specs, facing

DT = torch.float64
PROBE = 1e-3                                        # the start point's ray leaves this far above the surface
FINEST, COARSEST = 7, 2                             # cells of a patch's grid: 2^level along u and v
PER_NODE = 32                                       # arrivals of a patch for each node of its finest grid, at least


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


def _refine(coarse):
    """Values at the nodes of the grid with twice the cells, by linear interpolation: [.., n + 1, n + 1, C]."""
    up = lambda x: torch.stack((x[:, :-1], (x[:, :-1] + x[:, 1:]) / 2), 2).flatten(1, 2)
    rows = torch.cat((up(coarse), coarse[:, -1:]), 1)
    t = rows.transpose(1, 2)
    return torch.cat((up(t), t[:, -1:]), 1).transpose(1, 2)


def _restrict(fine):
    """Hat sums on the grid with half the cells from the sums on a grid (a coarse hat is a sum of fine ones)."""
    def half(x):
        out = x[:, ::2].clone()
        out[:, 1:] += .5 * x[:, 1::2]
        out[:, :-1] += .5 * x[:, 1::2]
        return out
    return half(half(fine).transpose(1, 2)).transpose(1, 2)


def _blur(x):
    """Mean over the 3 x 3 neighbourhood of a node (borders repeated)."""
    y = torch.nn.functional.pad(x[:, None], (1, 1, 1, 1), mode="replicate")
    return torch.nn.functional.avg_pool2d(y, 3, 1)[:, 0]


class DeltaChains:
    def __init__(self, adapter, carrier, *, surfaces=None, min_lobe="bin", count=1 << 22, batch=1 << 22, events=8,
                 seed=0, picks=4, threshold=1.5, keep=1 << 20):
        """surfaces: [len(specs)] bool, the chain surfaces (default: chain_surfaces with min_lobe).
        count: start points in all; batch: of one kernel pass. events: the longest chain (an excursion through a
        dielectric object is one event). picks: directions of arrival kept a cell. threshold: how many standard
        deviations the detail of a finer grid must stand out to be kept in full (see _smooth). keep: arrivals that
        stay as records (every k-th one with k times its flux) for the projection on a state's lattice; the maps
        take all of them. The adapter's scene must stand at the carrier's poses."""
        self.adapter, self.carrier, self.min_lobe = adapter, carrier, min_lobe
        self.surfaces = chain_surfaces(adapter, carrier, min_lobe) if surfaces is None else surfaces.bool()
        self.count, self.batch, self.events, self.seed = int(count), int(batch), int(events), int(seed)
        self.picks, self.threshold, self.keep = int(picks), float(threshold), int(keep)
        self.diel = [s for s in dielectric_specs(adapter) if bool(self.surfaces[s])]
        self.patches = torch.nonzero(self.surfaces[carrier.patch_surface])[:, 0]
        self.address = carrier_address(carrier)
        self.revision, self.records = None, None

    def __len__(self):
        return 0 if self.records is None else self.arrivals

    @property
    def empty(self):
        """True where the scene has no chain surface: there is nothing to trace or to read."""
        return len(self.patches) == 0

    # ------------------------------------------------------------------------------------------------ tracing
    def _points(self, patch, u, v):
        """Start points: world point, normal and area density of the chart at (patch, u, v)."""
        q = torch.stack((u, v, torch.full_like(u, .5), torch.full_like(u, .5)), -1).to(DT)
        p, n, _ = self.carrier.rays(patch, torch.zeros_like(patch), q)
        return p, n, self.carrier.chart_density(patch, q)

    def _numbers(self, patch, index, dims, seed):
        """dims low-discrepancy numbers in [0, 1) a start point: point ``index`` of its patch in an additive
        recurrence, shifted at random per patch."""
        gen = torch.Generator(device=patch.device).manual_seed(int(seed))
        shift = torch.randint(0, 1 << 32, (self.carrier.NP, dims), device=patch.device, generator=gen)
        step = torch.tensor(_lattice(dims), device=patch.device)
        return ((index[:, None] * step + shift[patch]) & 0xffffffff).to(DT) / 2 ** 32

    def _allocate(self, seed):
        """Start points of every chain patch: nine tenths by the flux the patch receives from the sources (a pilot of
        64 points a patch), one tenth by its area, so that a patch the pilot missed is still sampled."""
        car, m = self.carrier, 64
        patch = self.patches.repeat_interleave(m)
        x = self._numbers(patch, torch.arange(m, device=patch.device).repeat(len(self.patches)), 4, seed)
        p, n, dens = self._points(patch, x[:, 0], x[:, 1])
        si, own = self._probe(p, n, patch)
        gen = rng(len(patch), seed + 1)
        sample = None if self.adapter.spots else mi.Point2f(_float(x[:, 2]), _float(x[:, 3]))
        wl, value, lit = direct_light(self.adapter, si, gen, own, sample=sample)
        power = dr.select(lit, dr.sum(value) * dr.maximum(dr.dot(si.n, wl), 0.), 0.)
        power = (power.torch().to(DT) * dens).view(-1, m).mean(1) * car.patch_area[self.patches]
        area = car.patch_area[self.patches]
        self.received = float(power.sum())                  # flux [W, sum of RGB] the chain surfaces receive (pilot)
        if self.received <= 0:
            return torch.zeros_like(self.patches)
        share = .9 * power / power.sum() + .1 * area / area.sum()
        return (share * self.count).round().long().clamp_min(16)

    def _probe(self, p, n, patch):
        """The scene's own surface interaction at points of the carrier, seen from the patch's side, and whether the
        ray from just above the point met that surface."""
        a = self.adapter
        ray = mi.Ray3f(to_dr3(p + n * PROBE, mi.Point3f), to_dr3(-n))
        ray.maxt = 2 * PROBE
        si = a.scene.ray_intersect(ray)
        index = a.shape_index(si)
        si = facing(a, si, index, ray.d)
        own = si.is_valid() & dr.eq(index, mi.UInt32(mi.Int32(self.carrier.patch_surface[patch].to(torch.int32))))
        return si, own

    def trace(self, seed=None):
        """Trace the chains at the current poses and make the maps. Returns self."""
        seed = self.seed if seed is None else int(seed)
        self.revision, self.records = self.carrier.pose_revision, None
        self._maps, self.arrivals = None, 0
        if self.empty:
            return self
        number = self._allocate(seed * 1000003 + 17)
        total = int(number.sum())
        if not total:
            return self
        row = torch.repeat_interleave(torch.arange(len(number), dtype=torch.int32, device=number.device), number, output_size=total)
        parts = [self._pass(row[c0:c0 + self.batch], c0, number, seed) for c0 in range(0, total, self.batch)]
        rec = {k: torch.cat([p[k] for p in parts]) if len(parts) > 1 else parts[0][k] for k in parts[0]}
        del parts, row
        self.launched = total
        self._account(rec)
        self._reconstruct(rec, seed)
        return self

    def _starts(self, row, offset, number, seed):
        """Inside the kernel: start points (point, normal), the area each stands for and the numbers of its light point
        and of its first event. row: chain patch of every lane; offset: number of the first lane."""
        car, dev = self.carrier, self.carrier.device
        i32 = lambda t: mi.UInt32(mi.Int32(t.to(torch.int32).contiguous()))
        k, lane = i32(row), dr.arange(mi.UInt32, len(row))
        first = torch.cumsum(number, 0) - number
        index = lane + dr.opaque(mi.UInt32, offset) - dr.gather(mi.UInt32, i32(first), k)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        shift = i32(torch.randint(-(1 << 31), 1 << 31, (len(number) * 7,), device=dev, generator=gen, dtype=torch.long))
        x = [dr.minimum(mi.Float(index * step + dr.gather(mi.UInt32, shift, k * 7 + j)) * 2 ** -32, 1 - 2 ** -24)
             for j, step in enumerate(_lattice(7))]
        weight = dr.gather(mi.Float, _float(car.patch_area[self.patches] / number), k)
        points = carrier_points(car, self.patches)
        if points is not None:
            p, n = points(k, x[0], x[1])
        else:                                           # charts of mesh surfaces: from the carrier, in torch
            dr.eval(x)
            p, n, dens = self._points(self.patches[row.long()], x[0].torch(), x[1].torch())
            p, n, weight = to_dr3(p, mi.Point3f), to_dr3(n), weight * _float(dens)
        surface = dr.gather(mi.UInt32, i32(car.patch_surface[self.patches]), k)
        return p, n, weight, surface, mi.Point2f(x[2], x[3]), mi.Point3f(x[4], x[5], x[6])

    def _pass(self, row, offset, number, seed):
        a, car = self.adapter, self.carrier
        lanes = len(row)
        p, n, weight, start, pick_light, pick_event = self._starts(row, offset, number, seed * 1000003 + 29)
        o, d = mi.Point3f(p + n * PROBE), mi.Vector3f(-n)
        gen = rng(lanes, seed * 15485863 + offset + 7)
        table = mi.UInt32(mi.Int32(torch.cat((self.surfaces, self.surfaces.new_zeros(1))).to(torch.int32)))
        lane = dr.arange(mi.UInt32, lanes)
        ctx = mi.BSDFContext(mi.TransportMode.Importance)
        opaque = bool(self.surfaces.sum() > len(self.diel))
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
                if opaque:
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
        return {k: rec[k] for k in ("patch", "bin", "events", "u", "v", "zz", "pp", "wx", "wy", "wz", "fr", "fg", "fb")}

    def _account(self, rec):
        """The flux of the arrivals by their number of events, and the arrivals kept as records (``keep``)."""
        rows = torch.nonzero(rec["patch"] < self.carrier.NP)[:, 0]
        self.arrivals = len(rows)
        self._flux = torch.stack([torch.bincount(rec["events"], weights=rec[c], minlength=self.events + 1) for c in ("fr", "fg", "fb")], -1)
        k = max(1, -(-len(rows) // self.keep))
        rows = rows[::k]
        self.records = dict(patch=rec["patch"][rows].clone(), bin=rec["bin"][rows].clone(), events=rec["events"][rows].clone(),
                            q=torch.stack([rec[c][rows] for c in ("u", "v", "zz", "pp")], -1),
                            flux=torch.stack([rec[c][rows] for c in ("fr", "fg", "fb")], -1) * k)

    def _inside(self):
        many = getattr(self.adapter, "dielectrics", None)
        return int((many[0] if many else self.adapter.dielectric).get("max_internal", 32))

    # ------------------------------------------------------------------------------------------------ maps
    def _reconstruct(self, rec, seed):
        """The maps of the arrivals. A patch gets the finest grid (2^7 cells at most) that leaves PER_NODE arrivals a
        node on average: hat sums of the flux there (and of its squares, for the noise), smoothed by ``_smooth``, and
        ``picks`` directions of arrival a cell (``_directions``). The grids lie one after the other in one buffer,
        the patches with the finest grids first; the last grid takes the lanes that arrived nowhere."""
        car, dev = self.carrier, self.carrier.device
        patch = rec["patch"].long()
        count = torch.bincount(patch, minlength=car.NP + 1)
        level = torch.floor(torch.log2((count / PER_NODE).clamp_min(1.)) / 2).long().clamp(COARSEST, FINEST)
        level = torch.where(count > 0, level, torch.full_like(level, -1))
        level[car.NP] = -1
        order = torch.argsort(level, descending=True, stable=True)
        order = order[:int((level >= 0).sum())]
        n = 1 << level[order]
        zero = torch.zeros(1, dtype=torch.long, device=dev)
        at_node, at_cell = (torch.cat((zero, torch.cumsum(x, 0))) for x in ((n + 1) ** 2, n * n))
        nodes, cells = int(at_node[-1]), int(at_cell[-1])
        side = torch.ones(car.NP + 1, dtype=torch.long, device=dev)                 # one cell for everything else
        offset, cell_offset = torch.full_like(side, nodes), torch.full_like(side, cells)
        side[order], offset[order], cell_offset[order] = n, at_node[:-1], at_cell[:-1]
        # hat sums: RGB and the squares
        m = side[patch]
        x, y = rec["u"].clamp(0, 1) * m, rec["v"].clamp(0, 1) * m
        i, j = torch.minimum(x.long(), m - 1), torch.minimum(y.long(), m - 1)
        fx, fy = x - i, y - j
        lum = (rec["fr"] + rec["fg"] + rec["fb"]) / 3
        sums = torch.zeros((nodes + 4, 4), dtype=torch.float32, device=dev)
        value = torch.stack((rec["fr"], rec["fg"], rec["fb"], lum * lum), -1)
        at = offset[patch] + i * (m + 1) + j
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            w = (fx if a else 1 - fx) * (fy if b else 1 - fy)
            sums.index_add_(0, at + (m + 1 if a else 0) + b, value * torch.stack((w, w, w, w * w), -1))
        del value, fx, fy, x, y, at
        cell = cell_offset[patch] + i * m + j
        del i, j, m, patch
        per = [int((level[order] == l).sum()) for l in range(FINEST + 1)]           # patches of every level
        self.irradiance = self._smooth(order, per, sums[:nodes]).float()
        self.arrival = self._directions(per, cells, cell, lum, rec, seed)
        self.level = level[:car.NP]
        i32 = lambda t: mi.UInt32(mi.Int32(t.to(torch.int32).contiguous()))
        has = self.level >= 0
        zero = torch.zeros_like(self.level)
        self._maps = dict(has=i32(has.long()), offset=i32(torch.where(has, offset[:car.NP], zero)), cells=i32(torch.where(has, cell_offset[:car.NP], zero)),
                          n=i32(torch.where(has, side[:car.NP], zero)),
                          E=mi.Float(self.irradiance.reshape(-1).contiguous()), way=mi.Float(self.arrival.reshape(-1).contiguous()))
        dr.eval(*self._maps.values())

    def _area(self, patches, n):
        """Area behind every hat function of the grid with n cells, [len(patches), n + 1, n + 1]."""
        car = self.carrier
        axis = torch.full((n + 1,), 1 / n, dtype=DT, device=car.device)
        axis[0] *= .5
        axis[-1] *= .5
        mass = car.node_mass(n + 1)
        along = axis.expand(len(patches), n + 1) if mass is None else mass[patches]
        return car.patch_area[patches][:, None, None] * along[:, :, None] * axis[None, None, :]

    def _edges(self, patches, values, variance):
        """The hat of a node on a patch edge covers one side of the node only, so its mean stands for a point inside
        the patch (its centroid, a third of a cell in). The value at the edge itself: the line through the edge
        node's and its neighbour's means, continued to the edge. Without it neighbouring patches meet in a step
        wherever the irradiance has a slope. variance: that of the values; returns both for the edge values."""
        n = values.shape[1] - 1
        centre = self.carrier.node_centroid(n + 1)
        if centre is None:
            first = last = values.new_full((1, 1, 1), 1 / 2)                    # (1/3) / (1 - 1/3)
        else:
            c = centre[patches].to(values.dtype)
            first = (c[:, 0] / (c[:, 1] - c[:, 0]).clamp_min(1e-6)).clamp(0, 1)[:, None, None]
            last = ((1 - c[:, -1]) / (c[:, -1] - c[:, -2]).clamp_min(1e-6)).clamp(0, 1)[:, None, None]
        for x, square in ((values, False), (variance[..., None], True)):
            move = (lambda a, b, f: (1 + f) ** 2 * a + f ** 2 * b) if square else (lambda a, b, f: a + f * (a - b))
            x = x.clone()
            x[:, 0], x[:, -1] = move(x[:, 0], x[:, 1], first), move(x[:, -1], x[:, -2], last)
            x[:, :, 0], x[:, :, -1] = move(x[:, :, 0], x[:, :, 1], .5), move(x[:, :, -1], x[:, :, -2], .5)
            if square:
                variance = x[..., 0]
            else:
                values = x
        return values, variance

    def _smooth(self, order, per, sums):
        """Irradiance at the nodes of the grids (``sums``: the hat sums, RGB and squares, of the patches in ``order``, whose
        finest levels descend; per[l]: patches with level l). The sums of all coarser grids follow exactly, so every
        grid gives an unbiased irradiance at its own resolution. From coarse to fine, the difference between a grid's
        irradiance and the interpolated coarser one is its detail; it is kept with the weight
        1 - (threshold x sigma)^2 / detail^2 (not below 0), both squares averaged over the neighbouring nodes, sigma the
        standard deviation of the grid's irradiance by the arrivals it rests on: detail that does not stand out of the
        noise is left out. All patches that have a level are taken together."""
        own, start = {}, 0
        for l in range(FINEST, COARSEST - 1, -1):
            n = 1 << l
            size = per[l] * (n + 1) ** 2
            own[l] = sums[start:start + size].view(per[l], n + 1, n + 1, 4)
            start += size
        # the squares of a coarse hat's weights cannot be had from the fine squares; they are close to the same
        # restriction (exact for arrivals at the nodes)
        grids = {FINEST: own[FINEST]}
        for l in range(FINEST - 1, COARSEST - 1, -1):
            grids[l] = torch.cat((_restrict(grids[l + 1]), own[l]))
        done, out = [], None
        for l in range(COARSEST, FINEST + 1):
            g = grids[l]
            if not len(g):
                break
            patches = order[:len(g)]
            area = self._area(patches, 1 << l)
            inv = torch.where(area > 0, 1 / area.clamp_min(1e-300), torch.zeros_like(area)).float()
            est, var = self._edges(patches, g[..., :3] * inv[..., None], g[..., 3] * inv ** 2)
            if out is not None:
                base = _refine(out[:len(g)])
                detail = est - base
                keep = (1 - self.threshold ** 2 * _blur(var) / _blur(detail.mean(-1) ** 2).clamp_min(1e-30)).clamp(0, 1)
                est = base + keep[..., None] * detail
            out = est
            finer = len(grids[l + 1]) if l < FINEST else 0
            done.append(out[finer:].clamp_min(0).reshape(-1, 3))        # the patches whose finest grid this is
        return torch.cat(done[::-1])

    def _directions(self, per, cells, cell, lum, rec, seed):
        """Directions of arrival [cells, picks, 3]. The arrivals are dealt to ``picks`` groups; the direction of a group in a
        cell is that of one of its arrivals there, drawn in proportion to their flux. A group without arrivals in a cell
        takes another group's direction, and a cell without any that of the next coarser cell that has some."""
        dev, m = cell.device, self.picks
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 3)
        lane = torch.arange(len(cell), device=dev)
        key = -torch.log(torch.rand(len(cell), device=dev, generator=gen).clamp_min(1e-30)) / lum.clamp_min(1e-30)
        slot = cell * m + lane % m
        best = torch.full(((cells + 1) * m,), math.inf, device=dev).scatter_reduce_(0, slot, key, "amin")
        won = torch.nonzero((key == best[slot]) & (lum > 0))[:, 0]
        held = torch.full(((cells + 1) * m,), -1, dtype=torch.long, device=dev)
        held[slot[won]] = won
        own, start = {}, 0
        for l in range(FINEST, COARSEST - 1, -1):
            k = 1 << l
            size = per[l] * k * k
            own[l] = tuple(x[start * m:(start + size) * m].view(per[l], k, k, m) for x in (best, held))
            start += size
        grids = {FINEST: own[FINEST]}
        for l in range(FINEST - 1, -1, -1):                             # the winner of four cells wins the coarser cell
            q, h = grids[l + 1]
            k = 1 << l
            q = q.view(-1, k, 2, k, 2, m).permute(0, 1, 3, 5, 2, 4).reshape(-1, k, k, m, 4)
            h = h.view(-1, k, 2, k, 2, m).permute(0, 1, 3, 5, 2, 4).reshape(-1, k, k, m, 4)
            q, at = q.min(-1)
            h = torch.gather(h, -1, at[..., None])[..., 0]
            grids[l] = tuple(torch.cat(x) for x in zip((q, h), own[l])) if l >= COARSEST else (q, h)
        done, out = [], None
        for l in range(0, FINEST + 1):
            q, h = grids[l]
            if not len(h):
                break
            other = torch.gather(h, -1, q.argmin(-1, keepdim=True))
            h = torch.where(h >= 0, h, other)
            if out is not None:
                h = torch.where(h >= 0, h, out[:len(h)].repeat_interleave(2, 1).repeat_interleave(2, 2))
            out = h
            finer = len(grids[l + 1][1]) if l < FINEST else 0
            if l >= COARSEST:
                done.append(out[finer:].reshape(-1, m))
        at = torch.cat(done[::-1])
        return torch.stack([rec[c][at] for c in ("wx", "wy", "wz")], -1)

    # ------------------------------------------------------------------------------------------------ reads
    def look_up(self, patch, u, v, pick, active):
        """At read points inside a kernel (patch UInt32, chart coordinates, one random number): the irradiance of the
        chains' light (Color3f), a direction it arrives from (world, away from the surface) and the lanes that have
        any. The light scattered towards a direction w is irradiance x f(arrival, w), f the response without its
        cosine."""
        zero = (mi.Color3f(0.), mi.Vector3f(0, 0, 1), mi.Bool(False))
        if getattr(self, "_maps", None) is None:
            return zero
        M = self._maps
        has = active & dr.neq(dr.gather(mi.UInt32, M["has"], patch, active), 0)
        off, n = dr.gather(mi.UInt32, M["offset"], patch, has), dr.gather(mi.UInt32, M["n"], patch, has)
        x, y = mi.Float(u) * n, mi.Float(v) * n
        i, j = dr.minimum(mi.UInt32(x), dr.maximum(n, 1) - 1), dr.minimum(mi.UInt32(y), dr.maximum(n, 1) - 1)
        fx, fy = x - i, y - j
        at = off + i * (n + 1) + j
        node = lambda k: dr.gather(mi.Color3f, M["E"], k, has)
        E = (1 - fx) * ((1 - fy) * node(at) + fy * node(at + 1)) + fx * ((1 - fy) * node(at + n + 1) + fy * node(at + n + 2))
        cell = (dr.gather(mi.UInt32, M["cells"], patch, has) + i * n + j) * self.picks + dr.minimum(mi.UInt32(pick * self.picks), self.picks - 1)
        return E, dr.normalize(dr.gather(mi.Vector3f, M["way"], cell, has)), has

    def incident(self, field, events=None, patches=None):
        """field (an incident state) += the projection of the arrivals on its lattice. events: chains of at most that
        many events; patches: [NP] bool, arrivals on these patches only."""
        if self.records is None:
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

    def flux(self, events=None):
        """RGB flux [W] that arrives at the surfaces off the chains (events: through chains of at most that many)."""
        if self.records is None:
            return torch.zeros(3, dtype=DT)
        return (self._flux if events is None else self._flux[:events + 1]).sum(0)


def _float(t):
    return mi.Float(t.to(torch.float32).contiguous())
