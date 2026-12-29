"""Global generator that carries light over a relation between patch cells: relation, responses on cells, generator, training."""

import math
import unittest

import torch

try:
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    HAVE_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    HAVE_CUDA = False

if HAVE_CUDA:
    import numpy as np

    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.physical.interop import index_torch
    from coflo.physical.tracing import depart, intersect
    from coflo.training import global_training as GT
    from coflo.training.targets import probe_states
    from coflo.transport.cell_relation import (DARK, FINE, CellRelation, Cells, RelationRays, _frames, bin_order, cell_areas, exposed_places, places_seen,
                                               ray_plan, trace_rays)
    from coflo.transport.cell_response import CellField, CellResponse, cell_flux
    from coflo.transport.field import FunctionalField
    from coflo.transport.layout import StateLayout, _volume
    from coflo.transport.operator import LayoutSpatial, apply_response, bin_directions
    from coflo.transport.relation_generator import CellGeometry, RelationGenerator
    from coflo.transport.relations import form_factors

DEPTH = 8
ALBEDO = dict(floor=.8, ceiling=.6, left=.3, right=.7, back=.5, front=.4, panel=.9)


class Lambert:
    def __init__(self, si, albedo):
        self.si, self.albedo = si, albedo

    def sample(self, wi, u1, u2, active, importance=False):
        wo = mi.warp.square_to_cosine_hemisphere(u2)
        return wo, mi.warp.square_to_cosine_hemisphere_pdf(wo), mi.Color3f(self.albedo), active & (wo.z > 1e-7)

    def eval(self, wi, wo, active, importance=False):
        return dr.select(active & (wo.z > 0), mi.Color3f(self.albedo / math.pi) * wo.z, 0.)


def rect(c, a, b):
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    n = np.cross(a, b)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a, b, n / np.linalg.norm(n), c
    return m


class Box:
    """Closed box seen from inside with a point light near one corner; every wall is Lambertian with its own albedo."""

    medium = None
    faces = dict(floor=([0, 0, -1], [1, 0, 0], [0, 1, 0]), ceiling=([0, 0, 1], [0, 1, 0], [1, 0, 0]),
                 left=([-1, 0, 0], [0, 1, 0], [0, 0, 1]), right=([1, 0, 0], [0, 0, 1], [0, 1, 0]),
                 back=([0, 1, 0], [1, 0, 0], [0, 0, 1]), front=([0, -1, 0], [0, 0, 1], [1, 0, 0]))

    def __init__(self, **more):
        self.faces = dict(self.faces, **more)
        d = {"type": "scene"}
        for k, m in self.faces.items():
            d[k] = dict(type="rectangle", id=k, to_world=mi.ScalarTransform4f(rect(*m).tolist()), bsdf=dict(type="diffuse"))
        self.scene = mi.load_dict(d)
        self.specs = [SurfaceSpec(k, "rect", tuple(map(tuple, rect(*m))), .5) for k, m in self.faces.items()]
        by_id = {s.id(): mi.ShapePtr(s) for s in self.scene.shapes()}
        self.ptrs = [by_id[s.shape_id] for s in self.specs]
        self.spots = (dict(pos=[.5, -.4, .3], rgb=[1., 2., .5], axis=[0, 0, 1], cos_cutoff=-2.),)

    def shape_index(self, si):
        index = mi.UInt32(len(self.specs))
        for i, ptr in enumerate(self.ptrs):
            index = dr.select(dr.eq(si.shape, ptr), mi.UInt32(i), index)
        return index

    def bind(self, si, active):
        table = mi.Float([ALBEDO[s.shape_id] for s in self.specs])
        return Lambert(si, dr.gather(mi.Float, table, self.shape_index(si), active))

    def reseed(self, value):
        pass


def diffuse(car, a_in, a_out, albedo):
    """Compiled operator of a Lambertian surface: the cosine distribution on the outgoing nodes for every incident node."""
    v = torch.as_tensor(_volume(a_out), dtype=torch.float64, device=car.device)
    out = (car.bin_projected / car.bin_projected.sum())[:, None] * torch.outer(v, v).reshape(1, -1)
    return (albedo * out.reshape(1, -1, 1)).expand(3, -1, car.NB * a_in ** 2).float().contiguous()


class Case:
    """Carrier, state layout, compiled operators and relation rays of a box."""

    def __init__(self, box, sizes):
        self.box, self.car = box, SurfaceCarrier(box.specs, device="cuda")
        car = self.car
        groups = [(g, torch.nonzero(car.patch_surface == g)[:, 0]) for g in range(len(box.specs))]
        self.layout = StateLayout.from_groups(car, groups, sizes, patch_size=.5)
        self.group_scale = lambda patch, q: (car.patch_surface[patch].clone(), torch.ones((len(patch), 3), dtype=torch.float64, device="cuda"))
        self.spatial = LayoutSpatial(self.layout, self.group_scale, per_node=64, seed=3)
        z = self.layout.sizes()
        self.ops = {(g, a_in, a_out): diffuse(car, a_in, a_out, ALBEDO[box.specs[g].shape_id])
                    for g, patches in groups for a_in, a_out in torch.unique(z[patches][:, [1, 3]], dim=0).tolist()}
        self.rays = trace_rays(box, car, 4096, seed=5)

    def geometry(self, space=2, angle=1):
        cells = Cells(self.car.NB, space, angle)
        return CellGeometry(self.car, CellRelation(self.rays, cells, self.car), self.rays, CellResponse(self.ops, self.spatial, self.layout, cells))

    def state(self, cells, name="s", seed=11, launches=1):
        return probe_states(self.box, self.car, {name: CellField(self.car, cells)}, DEPTH, 1 << 20, launches, seed)[name].flux()


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class RelationGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = Case(Box(), {0: (3, 5), 1: (2, 2), 2: (2, 3), 3: (2, 2), 4: (2, 2), 5: (3, 2)})
        cls.box, cls.car, cls.layout, cls.spatial, cls.ops, cls.rays = (getattr(cls.case, k) for k in ("box", "car", "layout", "spatial", "ops", "rays"))
        cls.geometry, cls.group_scale = staticmethod(cls.case.geometry), staticmethod(cls.case.group_scale)
        cls.source = staticmethod(lambda cells, seed=11, launches=1: cls.case.state(cells, "s", seed, launches))

    # ---------------------------------------------------------------- relation
    def test_rays_are_stratified_within_a_bin(self):
        order = bin_order(self.car, 4096)
        counts = torch.bincount(order, minlength=self.car.NB).double()
        torch.testing.assert_close(counts / 4096, self.car.bin_projected / self.car.bin_projected.sum(), rtol=1e-6, atol=0)
        point, part = ray_plan(3, order, torch.Generator(device="cuda").manual_seed(1), "cuda")
        self.assertTrue(bool(((point >= 0) & (point < FINE ** 2)).all()))
        for b in (0, 40, 63):
            at, inside = point[1][order == b], part[1][order == b]
            self.assertEqual(len(torch.unique(at)), len(at))                    # every ray of a bin from another place
            stratum = at // FINE // 4 * 4 + at % FINE // 4
            for i in range(0, len(at) - 15, 16):
                self.assertEqual(sorted(stratum[i:i + 16].tolist()), list(range(16)))
                self.assertEqual(sorted((inside[i:i + 16, 0] * 4 + inside[i:i + 16, 1]).tolist()), list(range(16)))
        use = torch.bincount(ray_plan(200, order, torch.Generator(device="cuda").manual_seed(2), "cuda")[0].reshape(-1), minlength=FINE ** 2)
        self.assertLess(float((use / use.float().mean() - 1).abs().max()), .1)  # all places are used alike

    def test_rays_leave_along_their_bin(self):
        car, rays = self.car, self.rays
        rows = torch.randint(0, len(rays.patch), (20000,), generator=torch.Generator(device="cuda").manual_seed(3), device="cuda")
        patch, bins, q = rows // 4096, rays.bin_in.long()[rows % 4096], rays.coordinates(rays.q_in[rows]).double()
        point, normal, tangent, uv = _frames(car, patch, q[:, :2])
        x, n, w = car.rays(patch, bins, torch.cat((uv, q[:, 2:]), 1))
        local = bin_directions(car.nz, car.nphi, bins, q[:, 2], q[:, 3])
        torch.testing.assert_close(tangent * local[:, :1] + torch.linalg.cross(normal, tangent) * local[:, 1:2] + normal * local[:, 2:], w, rtol=0, atol=1e-9)
        torch.testing.assert_close(point, x)
        # what a ray reached is what a new ray with the stored address meets, up to the bytes of the address
        si, index, valid = intersect(self.box, depart(x, w, torch.ones_like(x)))
        surface = index_torch(index)
        hit = rays.patch[rows] >= 0
        same = (car.patch_surface[rays.patch[rows].long().clamp_min(0)] == surface)[hit & valid.torch().bool()]
        self.assertGreater(float(same.float().mean()), .99)

    def test_what_the_places_of_a_patch_see(self):
        """places_seen: in a closed box a patch in nearly every direction, on the surface that a new ray of the same place and bin meets."""
        car, P = self.car, self.car.NP
        seen = places_seen(self.rays, car)
        self.assertEqual(tuple(seen.shape), (P, 16, car.NB))
        self.assertTrue(bool(((seen >= 0) & (seen <= P + 1)).all()))
        self.assertLess(float((seen >= P).float().mean()), 1e-2)
        patch, at, bins = (x.reshape(-1) for x in torch.meshgrid(*(torch.arange(n, device="cuda") for n in (P, 16, car.NB)), indexing="ij"))
        middle = torch.full((len(at),), .5, dtype=torch.float64, device="cuda")
        x, n, w = car.rays(patch, bins, torch.stack(((at // 4 + .5) / 4, (at % 4 + .5) / 4, middle, middle), 1).double())
        si, index, valid = intersect(self.box, depart(x, w, torch.ones_like(x)))
        there = seen.view(-1).long()
        same = car.patch_surface[there.clamp_max(P - 1)] == index_torch(index)
        self.assertGreater(float(same[there < P].float().mean()), .85)          # another direction of the bin meets another wall now and then
        # the ray of a place starts there
        order = self.rays.bin_in.long()
        first = torch.searchsorted(order, torch.arange(car.NB, device="cuda"))
        q = self.rays.coordinates(self.rays.q_in.view(P, -1, 4)[:, (first + torch.arange(16, device="cuda")[:, None]).view(-1), :2])
        q = (q * 4).long().view(P, 16, car.NB, 2)
        self.assertTrue(torch.equal(q[..., 0] * 4 + q[..., 1], torch.arange(16, device="cuda").view(1, 16, 1).expand(P, 16, car.NB)))

    def test_exchange_between_patches(self):
        car = self.car
        F, open_fraction = form_factors(self.box, car, 1 << 16, 9)
        self.assertLess(float(open_fraction.max()), 1e-3)                       # a few rays leave through the box's edges
        whole = car.patch_area.float() * float(car.bin_projected.sum())
        for space, angle in ((1, 1), (2, 1), (4, 2)):
            cells = Cells(car.NB, space, angle)
            T = CellRelation(self.rays, cells, car)
            torch.testing.assert_close(T.measure.sum(1), whole, rtol=1e-5, atol=0)
            torch.testing.assert_close(T.leaving.view(car.NP, cells.places, -1).sum(2).clamp(max=1e9) >= T.measure.view(car.NP, cells.places, -1).sum(2) * .999,
                                       torch.ones((car.NP, cells.places), dtype=torch.bool, device="cuda"))
            # radiance one everywhere arrives as radiance one
            one = T.exchange(torch.ones((car.NP, cells.count, 1), device="cuda"))[..., 0]
            torch.testing.assert_close(one.sum(1), whole, rtol=.06, atol=0)
            self.assertAlmostEqual(float(one.sum() / whole.sum()), 1., delta=1e-3)
            # and the exchange between whole patches is area x pi x form factor, the same both ways
            G = torch.zeros((car.NP, cells.count, car.NP), device="cuda")
            G[torch.arange(car.NP), :, torch.arange(car.NP)] = 1.
            got = T.exchange(G).sum(1)
            torch.testing.assert_close(got, got.T, rtol=1e-5, atol=1e-6)
            independent = (F * (1 - F) * (1 / 8192 + 1 / 65536)).sum().sqrt()           # independent rays, 4,096 from each side and 65,536 in F
            self.assertLess(float((got / whole[:, None] - F).norm() / independent), 1.1)

    def test_a_tiny_patch_does_not_multiply_light(self):
        """Two patches that face each other, one 10^6 times smaller: one lucky ray of the large one must not count as exchange."""
        P, per, D = 2, 4096, self.car.NB

        class Pair:
            NP, NB, device, bin_projected = P, D, "cuda", self.car.bin_projected
            patch_area = torch.tensor([1., 1e-6], dtype=torch.float64, device="cuda")

        order = bin_order(Pair, per)
        patch = torch.full((P * per,), -1, dtype=torch.int32, device="cuda")
        patch[7], patch[per:] = 1, 0                                            # one ray of the large patch meets the small one, all of its rays the large one
        q = torch.randint(0, 256, (P * per, 4), dtype=torch.uint8, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
        rays = RelationRays(order.to(torch.uint8), q, patch, order.repeat(2).to(torch.uint8), q.flip(0))
        T = CellRelation(rays, Cells(D, 1, 1), Pair)
        self.assertLess(float(T.exchange(torch.ones((2, D, 1), device="cuda"))[1].sum() / T.measure[1].sum()), 1.001)
        light = torch.zeros((2, D, 1), device="cuda")
        light[1] = T.measure[1][:, None]
        self.assertLess(float(T.exchange(T.radiance(light)).sum() / light.sum()), 1.001)

    def test_hidden_places_receive_nothing(self):
        """A panel on the back wall, closer to it than the step with which rays leave a surface."""
        low, high = np.array([-.15, -.25]), np.array([.75, .45])                # its extent on the wall (x, z)
        c, h = (low + high) / 2, (high - low) / 2
        case = Case(Box(panel=([c[0], 1 - 2e-5, c[1]], [h[0], 0, 0], [0, 0, h[1]])), {g: (2, 2) for g in range(7)})
        car, wall = case.car, torch.nonzero(case.car.patch_surface == 4)[:, 0]
        geo = case.geometry(space=4)
        free = geo.relation.exposed
        others = torch.ones(car.NP, dtype=torch.bool, device="cuda")
        others[wall] = False
        self.assertGreater(float(free[others].min()), .99)
        # share of every cell outside the panel, from a dense grid of points of the cell
        g = (torch.arange(64, dtype=torch.float64, device="cuda") + .5) / 64
        q = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2)
        q = torch.cat((q, torch.full((len(q), 2), .5, dtype=torch.float64, device="cuda")), 1)
        off = []
        for p in wall.tolist():
            x = car.rays(torch.full((len(q),), p, device="cuda"), torch.zeros(len(q), dtype=torch.long, device="cuda"), q)[0]
            open_ = ~((x[:, 0] > low[0]) & (x[:, 0] < high[0]) & (x[:, 2] > low[1]) & (x[:, 2] < high[1]))
            at = Cells(1, 4, 1).index(torch.zeros(len(q), dtype=torch.long, device="cuda"), q)
            want = torch.zeros(16, device="cuda", dtype=torch.float64).index_add_(0, at, open_.double()) / 256
            off.append((free[p].double() - want).abs())
        self.assertLess(float(torch.stack(off).max()), .2)                      # a place at the edge is judged from one point
        self.assertLess(float(torch.stack(off).mean()), .015)
        # every ray of a point of the wall under the panel is dark, hardly one of a point beside it
        rays = case.rays
        x = car.rays(wall.repeat_interleave(4096), rays.bin_in.long().repeat(len(wall)),
                     torch.cat([rays.coordinates(rays.q_in[p * 4096:(p + 1) * 4096]) for p in wall.tolist()]).double())[0]
        inside = lambda m: (x[:, 0] > low[0] + m) & (x[:, 0] < high[0] - m) & (x[:, 2] > low[1] + m) & (x[:, 2] < high[1] - m)
        dark = torch.cat([rays.patch[p * 4096:(p + 1) * 4096] for p in wall.tolist()]) == DARK
        self.assertTrue(bool(dark[inside(.005)].all()))
        self.assertLess(float(dark[~inside(-.005)].float().mean()), 1e-3)       # a few rays pass the edges of the box
        dark = (places_seen(rays, car)[wall] == car.NP + 1).float().mean(2)    # [wall patches, 16]
        self.assertEqual(float(dark[free[wall] == 0].min()), 1.)
        self.assertLess(float(dark[free[wall] == 1].mean()), .02)
        # and the light carried over the relation is the traced one, on the wall behind the panel as elsewhere
        target = case.state(Cells(car.NB), "Yg", 21, 4)
        with torch.no_grad():
            pred = RelationGenerator(depth=DEPTH, space=4, prior="compiled").cuda().outgoing(geo, case.state(geo.cells, "s", 11, 4))[1]
        error = lambda i: float((pred[i].sum(1) - target[i].sum(1)).norm() / target[i].sum(1).norm())
        self.assertLess(error(others), .02)
        self.assertLess(error(wall), .03)

    def test_hidden_share_of_a_place(self):
        hold = torch.full((1, FINE, FINE), 64., device="cuda")
        for edge in (.31, .5, .77):                                             # hidden left of the edge; a third of the rays beside it is dark
            left = (torch.arange(FINE, device="cuda") + 1) / FINE
            part = ((left - edge) * FINE).clamp(0, 1)                           # exposed part of every column
            got = exposed_places(hold, hold * (part * 2 / 3)[None, :, None])
            self.assertAlmostEqual(float(got.mean()), 1 - edge, delta=1e-5)
        self.assertEqual(float(exposed_places(hold, hold * .2).min()), 1.)      # dark rays alone hide nothing
        self.assertEqual(float(exposed_places(hold, hold * 0).max()), 0.)

    def test_area_of_the_cells(self):
        torch.testing.assert_close(cell_areas(self.car, 4), torch.full((self.car.NP, 16), 1 / 16, device="cuda"))

        class Cone:                                                             # area grows with u: a quarter of it below u = 1/2
            NP, device, NB = 5, "cuda", 64

            @staticmethod
            def uniform_q(patch, q):
                return torch.cat((q[:, :1].sqrt(), q[:, 1:]), 1)

        want = (torch.arange(1, 9, device="cuda") ** 2 - torch.arange(8, device="cuda") ** 2).float() / 64
        got = cell_areas(Cone, 8)
        torch.testing.assert_close(got.view(5, 8, 8), (want[:, None] / 8).expand(5, 8, 8), rtol=0, atol=2e-4)

    def test_gradient_of_the_exchange_is_its_transpose(self):
        cells = Cells(self.car.NB, 2, 1)
        T = CellRelation(self.rays, cells, self.car)
        L = torch.rand((self.car.NP, cells.count, 3), device="cuda", requires_grad=True)
        y = torch.rand((self.car.NP, cells.count, 3), device="cuda")
        out = T.exchange(L)
        out.backward(y)
        self.assertAlmostEqual(float((out.detach() * y).double().sum() / (L.detach() * L.grad).double().sum()), 1., delta=1e-5)
        torch.testing.assert_close(L.grad, T.exchange(y))

    # ---------------------------------------------------------------- states and responses on cells
    def test_flux_of_a_state_on_cells(self):
        car, gen = self.car, torch.Generator(device="cuda").manual_seed(2)
        n = 200000
        patch, bins = torch.randint(0, car.NP, (n,), generator=gen, device="cuda"), torch.randint(0, car.NB, (n,), generator=gen, device="cuda")
        q, flux = torch.rand((n, 4), generator=gen, dtype=torch.float64, device="cuda"), torch.rand((n, 3), generator=gen, device="cuda")
        for field in (FunctionalField(car, 5, 7), self.layout.incident_field()):
            field.add(patch, bins, q, flux)
            cells = Cells(car.NB, 2, 2)
            got = cell_flux(field, cells)
            torch.testing.assert_close(got.sum((0, 1)), field.total().to(got.dtype), rtol=1e-4, atol=1e-3)
            # the mean radiance at points of a cell times the cell's measure
            p, c = 37, 1234 % cells.count
            place, rest = divmod(c, cells.directions)
            b, inside = divmod(rest, 4)
            u = torch.rand((200000, 4), generator=gen, dtype=torch.float64, device="cuda")
            low = torch.tensor([place // 2, place % 2, inside // 2, inside % 2], device="cuda")
            points = (low + u) / 2
            full = torch.full((len(u),), p, device="cuda")
            mean = field.radiance(full, torch.full_like(full, b), points).double().mean(0)
            measure = float(car.patch_area[p] * car.bin_projected[b]) / 16
            torch.testing.assert_close(got[p, c].double(), mean * measure, rtol=1e-2, atol=1e-6)

    def test_response_on_cells_is_the_lattice_response(self):
        cells = Cells(self.car.NB, 2, 1)
        incident = self.layout.incident_field()
        probe_states(self.box, self.car, dict(s=incident), DEPTH, 1 << 18, 1, 4)
        out = cell_flux(apply_response(incident, self.ops, self.spatial, layout=self.layout), cells)
        geo = self.geometry()
        E = cell_flux(incident, cells).view(self.car.NP, 4, -1, 3)
        got = RelationGenerator.respond(geo, geo.response.R, E).reshape(out.shape)
        per_patch = lambda x: x.view(self.car.NP, -1, 3).sum(1)
        torch.testing.assert_close(per_patch(got), per_patch(out), rtol=1e-3, atol=1e-6)
        self.assertLess(float((got - out).norm() / out.norm()), .06)            # the lattice smooths light over the cell edges

    # ---------------------------------------------------------------- generator
    def test_untrained_forms(self):
        geo = self.geometry()
        compiled = RelationGenerator(depth=DEPTH, space=2, prior="compiled").cuda().local(geo)
        torch.testing.assert_close(compiled, geo.response.R, rtol=1e-3, atol=1e-5)
        grey = RelationGenerator(depth=DEPTH, space=2).cuda().local(geo)
        torch.testing.assert_close(grey, (.5 * geo.share)[None, None, :, None].expand_as(grey), rtol=1e-4, atol=1e-7)

    def trained_like(self, prior, seed=1):
        torch.manual_seed(seed)
        net = RelationGenerator(depth=DEPTH, space=2, prior=prior).cuda()
        for m in (net.shape[-1], net.keep[-1]):
            torch.nn.init.normal_(m.weight, std=.5)
        return net

    def test_linear_nonnegative_and_passive(self):
        geo = self.geometry()
        for prior in RelationGenerator.PRIORS:
            net = self.trained_like(prior)
            with torch.no_grad():
                a, b = (torch.rand((geo.P, geo.cells.count, 3), device="cuda") for _ in range(2))
                run = lambda x: net.outgoing(geo, x)
                (Ga, Ta), (Gb, Tb), (Gc, Tc) = run(a), run(b), run(2 * a + b)
                self.assertGreaterEqual(float(Ga.min()), 0.)
                self.assertLess(float((Gc - 2 * Ga - Gb).norm() / Gc.norm()), 1e-5)
                self.assertLess(float((Tc - 2 * Ta - Tb).norm() / Tc.norm()), 1e-5)
                self.assertEqual(float(run(0 * a)[1].abs().max()), 0.)
                local = net.local(geo)
                self.assertLess(float(local.sum(2).max()), 1.)
                orders = net.outgoing(geo, a, per_order=True)[2]
                total = [float(o.sum()) for o in orders]
                self.assertTrue(all(y < x for x, y in zip(total, total[1:])))

    def test_gradient_against_differences(self):
        geo = self.geometry()
        source = self.source(geo.cells)
        for prior in RelationGenerator.PRIORS:
            net = self.trained_like(prior).double()
            geo64 = geo
            weight = net.keep[-1].bias
            f = lambda: net.float().outgoing(geo64, source)[1].double().pow(2).sum()
            loss = f()
            grad = torch.autograd.grad(loss, net.keep[-1].bias)[0].double()
            step = 3e-2
            got = []
            for i in range(3):
                values = []
                for sign in (1, -1):
                    with torch.no_grad():
                        net.keep[-1].bias[i] += sign * step
                        values.append(float(f()))
                        net.keep[-1].bias[i] -= sign * step
                got.append((values[0] - values[1]) / (2 * step))
            torch.testing.assert_close(torch.tensor(got, dtype=torch.float64), grad.cpu(), rtol=2e-2, atol=1e-6 * float(loss))

    def test_incident_state_holds_the_exchanged_flux(self):
        geo = self.geometry()
        net = self.trained_like("descriptor")
        source = self.layout.incident_field()
        with torch.no_grad():
            self.assertEqual(float(GT.global_incident(net, geo, source).total().abs().sum()), 0.)
            probe_states(self.box, self.car, dict(s=source), DEPTH, 1 << 18, 1, 4)
            field = GT.global_incident(net, geo, source)
            flux = geo.relation.exchange(net.aggregate(geo, net.source(source, geo)))
            torch.testing.assert_close(field.total().float(), flux.sum((0, 1)), rtol=1e-3, atol=1e-6)
            cells = cell_flux(field, Cells(self.car.NB, 1, 1))
            torch.testing.assert_close(cells.sum(1), flux.sum(1), rtol=1e-3, atol=1e-6)     # patch by patch
            bins = flux.view(geo.P, geo.cells.places, -1, 3).sum(1)
            torch.testing.assert_close(cells, bins, rtol=1e-3, atol=1e-6)                   # and bin by bin

    # ---------------------------------------------------------------- against light tracing, and learning
    def test_compiled_form_against_the_traced_state(self):
        geo = self.geometry(space=4)
        target = probe_states(self.box, self.car, dict(Yg=CellField(self.car, Cells(self.car.NB))), DEPTH, 1 << 20, 4, 21)["Yg"].flux()
        with torch.no_grad():
            pred = RelationGenerator(depth=DEPTH, space=4, prior="compiled").cuda().outgoing(geo, self.source(geo.cells, launches=4))[1]
            later = RelationGenerator(depth=DEPTH, space=4, prior="compiled", start="E1").cuda().outgoing(geo, self.case.state(geo.cells, "E1", 11, 4))[1]
        for x in (pred, later):
            self.assertLess(float((x.sum(1) - target.sum(1)).norm() / target.sum(1).norm()), .015)
            self.assertLess(float((x - target).norm() / target.norm()), .03)

    def test_starting_from_the_single_flight_state(self):
        geo = self.geometry()
        a, b = self.trained_like("descriptor"), RelationGenerator(depth=DEPTH, space=2, start="E1").cuda()
        b.load_state_dict(a.state_dict())
        shape = (geo.P, geo.cells.places, geo.cells.directions, 3)
        with torch.no_grad():
            s = self.source(geo.cells)
            q = RelationGenerator.respond(geo, a.local(geo), s.view(shape)).view_as(s)
            E1 = geo.relation.exchange(geo.relation.radiance(q))                # e_2 as the relation itself carries it
            for x, y in zip(a.outgoing(geo, s), b.outgoing(geo, E1)):
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-7)
        # the traced state E1 is the incidence of the light that left after the first event
        cells = Cells(self.car.NB)
        traced, left = self.case.state(cells, "E1", 11, 2), self.case.state(cells, "q", 11, 2)
        coupled = geo.relation.exchange(geo.relation.radiance(self.case.state(geo.cells, "q", 11, 2)))
        self.assertAlmostEqual(float(traced.sum() / left.sum()), 1., delta=1e-3)                # the box is closed
        self.assertLess(float((coupled.sum(1) - traced.sum(1)).norm() / traced.sum(1).norm()), .02)

    def test_pair_evaluation_removes_the_noise_of_the_target(self):
        geo = self.geometry()
        net = self.trained_like("descriptor")
        with torch.no_grad():
            source = self.source(geo.cells)
            truth = net.outgoing(geo, source)[1]
        gen = torch.Generator(device="cuda").manual_seed(7)
        noisy = lambda: truth * (1.1 + .5 * torch.randn(truth.shape, generator=gen, device="cuda"))         # a target 10 % above, 50 % noise
        a, b = (GT.CellRecord(geo, source, noisy(), .5) for _ in range(2))
        report = GT.evaluate_pair(net, a, b)
        for kind in GT.NORMALISERS:                                 # the noise-free loss of a prediction that is 1 / 1.1 of the light everywhere
            whole = [GT.CellRecord(geo, source, truth * 1.1, .5) for _ in range(2)]
            self.assertAlmostEqual(GT.evaluate_pair(net, *whole, kind=kind)["loss"] / GT.evaluate(net, whole[0], None, normaliser=kind)["loss"], 1., delta=1e-4)
        self.assertGreater(GT.evaluate(net, a, None)["rel_l2"], .4)
        self.assertAlmostEqual(report["rel_l2"], .1 / 1.1, delta=.02)
        self.assertAlmostEqual(report["patch_l2"], .1 / 1.1, delta=.02)
        for ratio in report["bands"]:
            self.assertAlmostEqual(ratio, 1 / 1.1, delta=.05)

    def test_a_generator_learns_the_materials_from_the_light(self):
        records = GT.CellRecords(lambda i: (self.box, self.car, self.group_scale), 1, self.ops, DEPTH, lambda car: Cells(car.NB, 2, 1),
                                 launches=2, packets=1 << 20, seed=100, layout=lambda car: self.layout, static=True)
        record = records.load(0, 77)
        for kind in GT.NORMALISERS:
            torch.manual_seed(0)
            net = RelationGenerator(depth=DEPTH, space=2)
            history = GT.train(net, records, None, steps=250, seed=1, chunk=None, steps_per_record=125, lr=1e-2, lr_final=1e-4, warmup=10, clip=1.,
                               normaliser=kind)
            report = GT.evaluate(net, record, None)
            self.assertLess(history[-1]["loss"], .02 * history[0]["loss"], kind)
            self.assertLess(report["patch_l2"], .03, kind)
            for ratio in report["flux_ratio"]:
                self.assertAlmostEqual(ratio, 1., delta=.01, msg=kind)
            got = (net.local(record.geo).detach().sum(2) * record.geo.share).sum(2).mean(1).cpu()   # arriving light the same in every direction
            want = torch.tensor([list(ALBEDO.values())[u[0]] for u in record.geo.response.units])
            torch.testing.assert_close(got, want, rtol=0, atol=.04, msg=kind)


if __name__ == "__main__":
    unittest.main()
