"""Read state with the material applied at the read point (coflo.transport.material_readout): the closed-form
spatial projection, the rows of multi-group faces, and what a read across a material boundary and a texture returns."""
import math
import types
import unittest

import torch

from coflo.transport.material_readout import plain_weights

HAVE_CUDA = torch.cuda.is_available()
DT = torch.float64
ALBEDO = 0.6

if HAVE_CUDA:
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.transport.field import FunctionalField, PatchLattices
    from coflo.transport.layout import StateLayout
    from coflo.transport.material_readout import MaterialReadout
    from coflo.transport.operator import AngularCompiler, SpatialWeights, apply_response
    from coflo.transport.readout import assembled

I4 = tuple(map(tuple, torch.eye(4, dtype=DT).tolist()))
EDGE = 0.13                 # the line between the two materials of the first surface, inside its patches
LIFT = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 3.), (0., 0., 0., 1.))


def lambert(wi):
    n = len(wi)
    u = torch.rand(n, 2, dtype=DT, device="cuda")
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
    return wo, torch.full((n, 3), ALBEDO, dtype=DT, device="cuda"), torch.ones(n, dtype=torch.bool, device="cuda")


def texture(p):
    return 0.6 + 0.3 * torch.sin(9 * p[:, 1])


def incident_of(car, f):
    """An incident (7, 7) state whose radiance is f(world point) in every direction."""
    field = FunctionalField(car, 7, 7)
    dev = car.device
    grid = torch.arange(7, dtype=DT, device=dev) / 6
    iu, iv = torch.meshgrid(grid, grid, indexing="ij")
    patch = torch.arange(car.NP, device=dev).repeat_interleave(49)
    half = torch.full((len(patch),), .5, dtype=DT, device=dev)
    q = torch.stack((iu.reshape(-1).repeat(car.NP), iv.reshape(-1).repeat(car.NP), half, half), -1)
    point = car.rays(patch, torch.zeros_like(patch), q)[0]
    value = f(point).view(car.NP, 1, 49, 1)
    volume = field._node_volume.view(1, 1, 49, 49)
    measure = (car.patch_area[:, None] * car.bin_projected[None, :]).view(car.NP, car.NB, 1, 1)
    field.values = (value * volume * measure).reshape(-1, 1).expand(-1, 3).float().contiguous()
    return field


class PlainWeightsTest(unittest.TestCase):
    def test_closed_form_is_the_mean_of_the_sampled_weights(self):
        dev = "cuda" if HAVE_CUDA else "cpu"
        W0 = plain_weights(7, 5, dev, DT)
        self.assertEqual(tuple(W0.shape), (25, 49))
        self.assertLess(float((W0.sum(0) - 1).abs().max()), 1e-12)             # every incident node keeps its flux
        # a constant incident density gives the constant outgoing density, exactly
        vol = lambda size: torch.tensor([.5 if i in (0, size - 1) else 1. for i in range(size)], dtype=DT, device=dev) / (size - 1)
        v7, v5 = torch.kron(vol(7), vol(7)), torch.kron(vol(5), vol(5))
        self.assertLess(float((W0 @ v7 / v5 - 1).abs().max()), 1e-12)
        carrier = types.SimpleNamespace(device=dev, NP=256)
        unit = lambda patch, q: (torch.zeros(len(patch), dtype=torch.long, device=dev),
                                 torch.ones(len(patch), 3, dtype=DT, device=dev))
        W = SpatialWeights(carrier, 7, 5, unit, per_node=64, seed=3).groups[0][1].double().mean((0, 1))
        self.assertLess(float((W - W0).abs().max()), 2e-3)                      # measured 4e-4 (sampling error of the mean)


@unittest.skipUnless(HAVE_CUDA, "CUDA required")
class MaterialReadoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = car = SurfaceCarrier([SurfaceSpec("a", "rect", I4, 0.5), SurfaceSpec("b", "rect", LIFT, 0.5)], device="cuda")
        first = car.patch_surface == 0

        def group_scale(patch, q):
            p = car.rays(patch, torch.zeros_like(patch), q)[0]
            two = first[patch] & (p[:, 0] > EDGE)                   # surface a: two materials, split inside patches
            return two.long(), texture(p)[:, None].expand(-1, 3).contiguous()
        cls.group_scale = staticmethod(group_scale)
        torch.manual_seed(0)                                        # lambert draws from the global generator
        K = AngularCompiler(4, 16, 7, 11).compile([lambert], 512, seed=1)
        cls.ops = {0: K, 1: K * 0.5}                                # the second material: half the albedo
        cls.spatial = SpatialWeights(car, 7, 5, group_scale, per_node=64, seed=2)
        cls.readout = MaterialReadout(car, cls.spatial)
        cls.f = staticmethod(lambda p: 1 + 0.3 * p[:, 0] - 0.2 * p[:, 1])
        cls.x = incident_of(car, cls.f)
        cls.state = cls.readout.respond(cls.x, cls.ops).assemble()

    def points(self, x, y, surface=0):
        """Read at world points (x, y) of a surface, looking along its normal: (radiance [n], patch, q)."""
        car = self.car
        n = len(x)
        p = torch.stack((x, y, torch.full_like(x, 3. if surface else 0.)), -1)
        w = torch.tensor([[0.2, 0.1, 1.]], dtype=DT, device="cuda").expand(n, 3)
        w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
        patch, bins, q, _ = car.address(torch.full((n,), surface, dtype=torch.long, device="cuda"), p, w)
        return patch, bins, q, p

    def test_rows_of_the_second_group_where_it_occurs_and_beside_it(self):
        car, r = self.car, self.readout
        held = self.spatial.groups[1][0]
        self.assertEqual([g for g, _ in r.extra], [1])
        rows = r.extra[0][1]
        self.assertTrue(bool(torch.isin(held, rows).all()))
        self.assertLess(len(held), len(rows))                       # the neighbours, with which the assembly joins them
        self.assertLess(len(rows), int((car.patch_surface == 0).sum()))
        self.assertEqual(r.rows, car.NP + len(rows))
        self.assertTrue(bool((r.primary == 0).all()))
        patch = torch.arange(car.NP, device="cuda")
        one = torch.ones_like(patch)
        row = r.extra_row(patch, one)
        self.assertTrue(bool((row[rows] >= car.NP).all()))
        self.assertTrue(bool((row[~torch.isin(patch, rows)] == -1).all()))   # and all of surface b, which never holds group 1
        self.assertTrue(bool((r.extra_row(patch, torch.zeros_like(patch)) == -1).all()))
        self.assertEqual(self.state.values.shape[0], r.rows * car.NB * 25 * 121)

    def test_read_is_the_material_of_the_read_point_times_the_smooth_response(self):
        g = torch.Generator(device="cuda").manual_seed(4)
        n = 4000
        xy = (torch.rand(n, 2, generator=g, dtype=DT, device="cuda") * 2 - 1) * 0.85     # away from the face border
        patch, bins, q, p = self.points(xy[:, 0], xy[:, 1])
        got = self.state.radiance(patch, bins, q)[:, 0].double()
        albedo = torch.where(p[:, 0] > EDGE, ALBEDO * 0.5, ALBEDO)
        want = albedo * texture(p) * self.f(p)
        ratio = got / want
        # in one direction the compiled operator is off by one factor (its own sampling error, a few per cent at 512
        # samples a node); over the face the read follows material, texture and the linear incident field exactly
        self.assertLess(abs(float(ratio.mean()) - 1), 0.1)
        self.assertLess(float(ratio.std() / ratio.mean()), 1e-5)     # measured 2e-7

    def test_a_material_boundary_inside_a_patch_stays_sharp(self):
        y = torch.linspace(-0.8, 0.8, 200, dtype=DT, device="cuda")
        step = torch.full_like(y, 1e-4)
        lo = self.points(EDGE - step, y)
        hi = self.points(EDGE + step, y)
        ratio = (self.state.radiance(*hi[:3])[:, 0] / self.state.radiance(*lo[:3])[:, 0]).double()
        self.assertLess(float((ratio / 0.5 - 1).abs().max()), 1e-3)
        # the outgoing state of the composition holds the boundary at the resolution of its lattice
        plain = assembled(apply_response(self.x, self.ops, self.spatial))
        blurred = (plain.radiance(*hi[:3])[:, 0] / plain.radiance(*lo[:3])[:, 0]).double()
        self.assertGreater(float(blurred.min()), 0.9)

    def test_further_rows_are_read_by_the_same_evaluator(self):
        same = self.readout.respond(self.x, {0: self.ops[0], 1: self.ops[0]}).assemble()
        g = torch.Generator(device="cuda").manual_seed(6)
        xy = torch.rand(2000, 2, generator=g, dtype=DT, device="cuda") * 2 - 1
        patch, bins, q, p = self.points(xy[:, 0], xy[:, 1])
        _, scale = self.group_scale(patch, q)
        base = same.base.radiance(patch, bins, q) * scale.float()
        self.assertTrue(bool((p[:, 0] > EDGE).any()))
        self.assertLess(float((same.radiance(patch, bins, q) - base).abs().max() / base.abs().max()), 1e-6)

    def test_one_material_and_constant_scale_is_the_outgoing_state(self):
        car = self.car
        unit = lambda patch, q: (torch.zeros(len(patch), dtype=torch.long, device="cuda"),
                                 torch.full((len(patch), 3), 0.7, dtype=DT, device="cuda"))
        spatial = SpatialWeights(car, 7, 5, unit, per_node=64, seed=5)
        readout = MaterialReadout(car, spatial)
        self.assertEqual((readout.rows, readout.extra), (car.NP, []))
        state = readout.respond(self.x, self.ops)
        plain = apply_response(self.x, self.ops, spatial)
        self.assertEqual(state.values.shape, plain.values.shape)
        # the outgoing state holds the scale and the sampling error of its weights; the read state holds neither
        rel = (state.values * 0.7 - plain.values).abs().max() / plain.values.abs().max()
        self.assertLess(float(rel), 0.02)                            # measured 0.6 %
        g = torch.Generator(device="cuda").manual_seed(8)
        xy = torch.rand(1000, 2, generator=g, dtype=DT, device="cuda") * 2 - 1
        patch, bins, q, _ = self.points(xy[:, 0], xy[:, 1], surface=1)
        self.assertLess(float((state.radiance(patch, bins, q) - state.base.radiance(patch, bins, q) * 0.7).abs().max()), 1e-6)

    def test_layout_rows_are_the_layouts_own(self):
        car = self.car
        unit = lambda patch, q: (car.patch_surface[patch], torch.full((len(patch), 3), 0.7, dtype=DT, device="cuda"))
        spatial = SpatialWeights(car, 7, 5, unit, per_node=64, seed=5)
        ops = {0: self.ops[0], 1: self.ops[1]}
        dense = MaterialReadout(car, spatial).respond(self.x, ops)
        layout = StateLayout(car, PatchLattices.uniform(car, 7, 7), PatchLattices.uniform(car, 5, 11))
        x = layout.incident_field([self.x.values.clone()])
        state = MaterialReadout(car, spatial, layout=layout).respond(x, ops)
        self.assertLess(float((state.blocks()[0] - dense.values).abs().max() / dense.values.abs().max()), 1e-5)
        with self.assertRaises(NotImplementedError):
            MaterialReadout(car, self.spatial, layout=layout)        # two groups on one face
        with self.assertRaises(AttributeError):
            state.values


if __name__ == "__main__":
    unittest.main()
