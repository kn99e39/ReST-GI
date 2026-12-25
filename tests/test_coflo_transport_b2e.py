"""Focused tests for the dielectric domain operator and the sequence-resolved filters (WL139 Phase B2e)."""

import math
import unittest
from types import SimpleNamespace

import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    import drjit as dr
    import mitsuba as mi
    from tests.test_coflo_transport_b1 import Box
    from coflo.geometry.convex import Domain, Rigid
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.materials.dielectric import PhysK
    from coflo.physical.tracing import Incidence
    from coflo.training.targets import probe_states
    from coflo.transport.coupling import BoundaryRays
    from coflo.transport.compose import _couple
    from coflo.transport.domain import DielectricOperator, ExitRays
    from coflo.transport.field import FunctionalField
    from coflo.transport.operator import apply_response

CENTRE, RADIUS = (0.2, -0.1, 0.3), 0.4


def inward_rays(n, seed):
    """Points on the sphere and travel directions into it (cosine-distributed about the inward normal)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    v = torch.randn(n, 3, generator=g, device="cuda", dtype=torch.float64)
    nrm = v / v.norm(dim=1, keepdim=True)
    u = torch.rand(n, 2, generator=g, device="cuda", dtype=torch.float64)
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    t = torch.linalg.cross(nrm, torch.tensor([[0.3, 0.5, 0.81]], device="cuda", dtype=torch.float64).expand(n, 3))
    t = t / t.norm(dim=1, keepdim=True)
    b = torch.linalg.cross(nrm, t)
    d = -(torch.sqrt(1 - u[:, 0]))[:, None] * nrm + (r * torch.cos(ph))[:, None] * t + (r * torch.sin(ph))[:, None] * b
    point = torch.tensor(CENTRE, device="cuda", dtype=torch.float64) + RADIUS * nrm
    flux = torch.rand(n, 3, generator=g, device="cuda", dtype=torch.float64)
    return point, d, flux


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestDielectricOperator(unittest.TestCase):
    """D on a lossless smooth sphere with the physical boundary response (PhysK): exits conserve the entering flux up
    to the trapped remainder; the exterior interface takes ray-level incidence when the incident state carries it."""

    @classmethod
    def setUpClass(cls):
        m = ((RADIUS, 0, 0, CENTRE[0]), (0, RADIUS, 0, CENTRE[1]), (0, 0, RADIUS, CENTRE[2]), (0, 0, 0, 1))
        floor = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -1), (0, 0, 0, 1))
        cls.car = SurfaceCarrier([SurfaceSpec("floor", "rect", floor, 0.5), SurfaceSpec("ball", "sphere", m, 0.2)],
                                 device="cuda")
        cls.dom = Domain("SPH", [("ball", (0, 0, 0), RADIUS)], faces=["sphere"], device="cuda")
        cls.rig = Rigid(None, CENTRE, device="cuda")

    def operator(self, interface):
        return DielectricOperator(self.car, 1, self.dom, self.rig, PhysK(self.dom), max_internal_hits=16,
                                  interface=interface)

    def with_rays(self, n=1 << 16, seed=1, launches=2):
        point, d, flux = inward_rays(n, seed)
        rays = BoundaryRays([1])
        rays.rows[1].append((point, d, flux))
        rays.launches = launches
        incident = FunctionalField(self.car, 7, 7)
        incident.boundary = rays
        return incident, flux.sum(0) / launches

    def on_ball(self, out):
        v = out.values.view(self.car.NP, -1, 3)
        ball = self.car.patch_surface == 1
        return v[ball].sum((0, 1)).double(), v[~ball].abs().sum().item()

    def test_ray_interface_conserves_flux(self):
        incident, total = self.with_rays()
        D = self.operator("rays")
        # `packets` bounds the kept exit rays (ExitRays.thin, unbiased but not exact): no thinning here, so they conserve flux
        out = D(incident, FunctionalField(self.car, 5, 11), launches=2, packets=1 << 20, seed=3)
        self.assertEqual(D.used, "rays")
        got, elsewhere = self.on_ball(out)
        self.assertEqual(elsewhere, 0.)
        exits = sum(l.exit.sum(0) for l in D.ledgers)          # ray flux is already per launch
        trapped = sum(l.trapped for l in D.ledgers)
        entered = sum(l.input for l in D.ledgers)
        self.assertGreater(float((entered / total).min()), 0.9999)                       # the rays enter the domain
        self.assertLess(float(((got - exits) / exits).abs().max()), 1e-5)                # every exit is encoded
        self.assertLess(float(((got + trapped - entered) / entered).abs().max()), 1e-5)  # lossless: in = out + trapped
        self.assertLess(float((trapped / entered).max()), 1e-3)
        kept = out.exits.get(1)[2].double().sum(0)                               # exits also kept as rays
        self.assertLess(float(((kept - got) / got).abs().max()), 1e-5)

    def test_state_interface_conserves_flux(self):
        incident, _ = self.with_rays()
        g = torch.Generator(device="cuda").manual_seed(5)
        ball = self.car.patch_surface == 1
        v = incident.values.view(self.car.NP, -1, 3)
        v[ball] = torch.rand(v[ball].shape, generator=g, device="cuda", dtype=v.dtype)
        D = self.operator("state")
        out = D(incident, FunctionalField(self.car, 5, 11), launches=2, packets=1 << 16, seed=4)
        self.assertEqual(D.used, "state")
        got, elsewhere = self.on_ball(out)
        self.assertEqual(elsewhere, 0.)
        entered = sum(l.input for l in D.ledgers) / 2
        trapped = sum(l.trapped for l in D.ledgers) / 2
        self.assertLess(float(((got + trapped - entered) / entered).abs().max()), 1e-5)

    def test_interface_choice(self):
        incident, _ = self.with_rays(n=1 << 10)
        D = self.operator("rays")
        D(FunctionalField(self.car, 7, 7), FunctionalField(self.car, 5, 11), launches=1, packets=1 << 8, seed=1)
        self.assertEqual(D.used, "state")                       # no rays on the incident state: sampled
        with self.assertRaises(ValueError):
            self.operator("atoms")

    def test_boundary_rays_keep_front_side_rays_of_their_boundaries(self):
        rays = BoundaryRays([1])
        n = 6
        inc = Incidence(torch.tensor([0, 1, 1, 1, 0, 1], device="cuda"), torch.arange(18., device="cuda").view(n, 3),
                        torch.ones(n, 3, device="cuda"), torch.full((n, 3), 2., device="cuda"),
                        torch.tensor([True, True, False, True, True, True], device="cuda"))
        rays.add(inc)
        rays.launches = 4
        point, travel, flux = rays.get(1)
        self.assertEqual(len(point), 3)
        self.assertTrue(torch.equal(travel, -torch.ones(3, 3, device="cuda")))
        self.assertTrue(torch.equal(flux, torch.full((3, 3), 0.5, device="cuda")))
        self.assertIsNone(rays.get(0))


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestSequenceFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")

    def test_group_filter_splits_the_response(self):
        car, NB = self.car, self.car.NB
        g = torch.Generator(device="cuda").manual_seed(2)
        n = NB * 9
        K = {k: torch.rand(3, n, n, generator=g, device="cuda") for k in (0, 1)}
        half = car.NP // 2
        patches = (torch.arange(half, device="cuda"), torch.arange(half, car.NP, device="cuda"))

        class Spatial:
            s_out = 3
            groups = {k: (p, torch.rand(len(p), 3, 9, 9, generator=g, device="cuda")) for k, p in enumerate(patches)}

        incident = FunctionalField(car, 3, 3)
        incident.values.copy_(torch.rand(incident.values.shape, generator=g, device="cuda"))
        full = apply_response(incident, K, Spatial).values
        a = apply_response(incident, K, Spatial, groups=[0]).values
        b = apply_response(incident, K, Spatial, groups=[1]).values
        self.assertLess(float((a + b - full).abs().max() / full.abs().max()), 1e-6)
        av = a.view(car.NP, -1, 3)
        self.assertEqual(float(av[half:].abs().max()), 0.)
        self.assertGreater(float(av[:half].abs().max()), 0.)

    def test_allow_filter_absorbs_disallowed_interactions(self):
        floor = self.box.specs.index(next(s for s in self.box.specs if s.shape_id == "floor"))
        run = lambda allow: probe_states(self.box, self.car, {"b1": FunctionalField(self.car, 5, 11)}, 2, 1 << 18, 1, 7,
                                         allow=allow)["b1"].values.view(self.car.NP, -1, 3)
        none = run(lambda order, si, index: mi.Bool(False))
        self.assertEqual(float(none.abs().max()), 0.)
        only = run(lambda order, si, index: dr.eq(index, floor))
        on_floor = self.car.patch_surface == floor
        self.assertGreater(float(only[on_floor].sum()), 0.)
        self.assertEqual(float(only[~on_floor].abs().max()), 0.)


    def test_coupling_traces_exit_rays_in_place_of_their_rows(self):
        car = self.car
        floor = self.box.specs.index(next(s for s in self.box.specs if s.shape_id == "floor"))
        out = FunctionalField(car, 5, 11)
        rows = car.patch_surface == floor
        v = out.values.view(car.NP, -1, 3)
        v[rows] = 1.0                                          # boundary rows (the camera's read) must not couple
        saved = out.values.clone()
        n = 1 << 14
        g = torch.Generator(device="cuda").manual_seed(4)
        xy = torch.rand(n, 2, generator=g, device="cuda") * 1.8 - 0.9
        point = torch.cat([xy, torch.full((n, 1), -1.0, device="cuda")], 1)
        d = torch.randn(n, 3, generator=g, device="cuda")
        d[:, 2] = d[:, 2].abs() + 0.1
        d = d / d.norm(dim=1, keepdim=True)
        out.exits = ExitRays()
        out.exits.add(floor, point, d, torch.full((n, 3), 1e-3, device="cuda"))
        incident = _couple(self.box, car, out, 2, 1 << 12, 9)
        self.assertTrue(torch.equal(out.values, saved))                         # rows restored
        total = incident.values.view(car.NP, -1, 3).sum((0, 1)).double()
        self.assertLess(float((total / (n * 1e-3) - 1).abs().max()), 1e-4)      # exactly the exit flux, traced once

    def test_rays_kept_at_a_boundary_carry_the_flux_its_rows_receive(self):
        """The rays kept for a ray-interface domain hold the incident state of its boundary, whatever the number of
        launches, and also where the outgoing state lies in host memory (one pass stands for all launches there)."""
        car = self.car
        floor = self.box.specs.index(next(s for s in self.box.specs if s.shape_id == "floor"))
        medium = SimpleNamespace(spec=floor, interface="rays")
        g = torch.Generator(device="cuda").manual_seed(8)
        values = torch.rand(FunctionalField(car, 5, 11).values.shape, generator=g, device="cuda")
        on_floor = car.patch_surface == floor
        for storage in (None, "host"):
            out = FunctionalField(car, 5, 11, values=values if storage is None else values.cpu(), storage=storage)
            self.assertEqual(out.streamed, storage == "host")
            for launches in (1, 3):
                incident = _couple(self.box, car, out, launches, 1 << 14, 9, medium)
                rows = incident.values.view(car.NP, -1, 3)[on_floor].sum((0, 1)).double()
                kept = incident.boundary.get(floor)[2].double().sum(0)
                self.assertGreater(float(rows.min()), 0.)
                self.assertLess(float((kept / rows - 1).abs().max()), 1e-4, (storage, launches))


if __name__ == "__main__":
    unittest.main()
