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
    from coflo.transport.operator import AngularCompiler
    from coflo.training import global_training as GT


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

    def test_training_reduces_the_loss(self):
        """Regression: the training loop must update the model (an optimiser step was missing in be32058a)."""
        import math

        def lambert(wi):
            n = len(wi)
            u = torch.rand(n, 2, dtype=torch.float64, device="cuda")
            r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
            wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
            return wo, torch.full((n, 3), .7, dtype=torch.float64, device="cuda"), torch.ones(n, dtype=torch.bool, device="cuda")

        ops = {0: AngularCompiler(self.car.nz, self.car.nphi, 7, 11).compile([lambert], 4096, seed=1)}

        def group_scale(patch, q):
            return torch.zeros(len(patch), dtype=torch.long, device="cuda"), \
                torch.ones(len(patch), 3, dtype=torch.float64, device="cuda")

        d = GT.build_record(self.box, self.car, group_scale, ops, 5, ([0., 0., 0.], 1.), launches=2, count=1 << 18,
                            seed=7, relation_rays=1024, to_cpu=False)

        class Memory:
            def __len__(self):
                return 1

            def load(self, index, visit, device="cuda"):
                return GT.Record(d, device)

        torch.manual_seed(0)
        model = GlobalGenerator(token=32, K=4, RHO=6, R_out=4).cuda()
        record = Memory().load(0, 0)
        patches = torch.arange(self.car.NP, device="cuda")
        GT.initialise_scale(model, record, ops)
        start = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            before = float(GT.chunk_loss(model, record, ops, patches))
        GT.train(model, Memory(), ops, steps=150, seed=3, chunk=48, steps_per_record=150, lr=3e-3, warmup=10)
        with torch.no_grad():
            after = float(GT.chunk_loss(model.eval(), record, ops, patches))
        moved = max(float((p.detach() - q).abs().max()) for p, q in zip(model.parameters(), start))
        self.assertGreater(moved, 1e-4)
        self.assertLess(after, before)            # the small box target is noise-dominated; any decrease is the check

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
