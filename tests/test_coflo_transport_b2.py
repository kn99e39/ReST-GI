"""Focused tests for the Global generator machinery (WL139 Phase B2b)."""

import unittest

import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    from tests.test_coflo_transport_b1 import Box
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.transport.coupling import source_state
    from coflo.transport.field import FunctionalField
    from coflo.transport.generator import GlobalGenerator, PatchGeometry
    from coflo.transport.relations import form_factors


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestGlobalGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        cls.F, cls.open = form_factors(cls.box, cls.car, 4096, 3)

    def test_closed_box_relations_are_complete(self):
        rows = self.F.sum(1)
        self.assertLess(float((rows - 1).abs().max()), 2e-3)
        self.assertLess(float(self.open.max()), 2e-3)
        self.assertEqual(float(self.F.diagonal().abs().max()), 0.)        # planar patches do not see themselves

    def test_generator_is_linear_non_negative_and_source_free(self):
        torch.manual_seed(0)
        model = GlobalGenerator(token=32, K=4, RHO=6, R_out=4).cuda()
        model.scale_ready.fill_(True)
        geo = PatchGeometry(self.car, self.F, self.open, torch.rand(self.car.NP, 16, device="cuda"),
                            ([0., 0., 0.], 1.))
        s1 = source_state(self.box, self.car, FunctionalField(self.car, 7, 7), 1 << 18, 1, 1)
        s2 = source_state(self.box, self.car, FunctionalField(self.car, 7, 7), 1 << 18, 1, 2)
        patches = torch.arange(self.car.NP, device="cuda")
        with torch.no_grad():
            m = lambda s: model.moments(s.values, self.car.NP, self.car.NB)
            e1, e2 = model(geo, m(s1), patches), model(geo, m(s2), patches)
            e12 = model(geo, m(s1) + 2 * m(s2), patches)
            zero = model(geo, torch.zeros_like(m(s1)), patches)
        self.assertGreaterEqual(float(e1.min()), 0.)
        self.assertEqual(float(zero.abs().max()), 0.)
        self.assertLess(float((e12 - e1 - 2 * e2).abs().max() / e12.abs().max()), 1e-5)

    def test_two_level_draw_matches_state(self):
        torch.manual_seed(1)
        field = FunctionalField(self.car, 3, 3)
        field.values.copy_(torch.rand_like(field.values) * (torch.rand_like(field.values[:, :1]) < .3))
        gen = torch.Generator(device="cuda").manual_seed(5)
        patch, bins, q, flux = field.draw(1 << 21, gen, cell_chunk=97)
        cell = patch * self.car.NB + bins
        got = torch.zeros(self.car.NP * self.car.NB, 3, dtype=torch.float64, device="cuda").index_add_(0, cell, flux.double())
        want = field.values.view(-1, field.lattice.per, 3).sum(1).double()
        self.assertLess(abs(float(got.sum() / want.sum()) - 1), 1e-6)            # RGB-summed flux is exact per draw
        self.assertLess(float((got.sum(0) / want.sum(0) - 1).abs().max()), 1e-2)   # channels in expectation
        busy = want.sum(1) > want.sum(1).mean()
        self.assertLess(float(((got - want).abs().sum(1)[busy] / want.sum(1)[busy]).mean()), .05)
        self.assertTrue(bool(((q >= 0) & (q <= 1)).all()))


if __name__ == "__main__":
    unittest.main()
