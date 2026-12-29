"""Focused tests for the Global generator machinery (WL139 Phase B2b)."""

import math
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

    def test_sender_summary_in_parts_is_the_same_function(self):
        """A carrier of more than SENDER_PATCHES patches is summarised part by part (memory only): same values, same gradients."""
        torch.manual_seed(0)
        model = GlobalGenerator(token=32, K=4, RHO=6, R_out=4).cuda()
        geo = PatchGeometry(self.car, self.F, self.open, torch.rand(self.car.NP, 16, device="cuda"), ([0., 0., 0.], 1.))
        moments = torch.rand((self.car.NP, self.car.NB, 5, 3), device="cuda")
        patches, runs = torch.arange(0, self.car.NP, 2, device="cuda"), []
        for size in (self.car.NP, max(1, self.car.NP // 3)):
            model.SENDER_PATCHES = size
            model.zero_grad(set_to_none=True)
            out = model(geo, moments, patches)
            (out * torch.linspace(.5, 1.5, out.numel(), device="cuda").view_as(out)).sum().backward()
            with torch.no_grad():
                torch.testing.assert_close(model(geo, moments, patches), out.detach(), rtol=1e-5, atol=0.)
            runs.append((out.detach(), {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}))
        (whole, g0), (parts, g1) = runs
        torch.testing.assert_close(parts, whole, rtol=1e-5, atol=0.)
        self.assertEqual(set(g0), set(g1))
        for k in g0:
            self.assertLess(float((g0[k] - g1[k]).norm() / g0[k].norm().clamp_min(1e-30)), 1e-4, k)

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

    def test_resumed_training_matches_uninterrupted(self):
        """An interrupted run continued from its checkpoint takes the same visits, patches and schedule."""
        import tempfile
        from pathlib import Path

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
        loads = []

        class Memory:
            def __len__(self):
                return 3

            def load(self, index, visit, device="cuda"):
                loads.append((index, visit))
                return GT.Record(d, device)

        def fresh():
            torch.manual_seed(0)
            m = GlobalGenerator(token=32, K=4, RHO=6, R_out=4).cuda()
            GT.initialise_scale(m, Memory().load(0, -1), ops)
            return m

        kw = dict(steps=40, seed=3, chunk=48, steps_per_record=6, lr=3e-3, warmup=5, checkpoint_every=8)
        with tempfile.TemporaryDirectory() as tmp:
            seen = []
            whole = GT.train(fresh(), Memory(), ops, checkpoint=Path(tmp) / "a.ckpt",
                             on_checkpoint=lambda m, s: seen.append(s), checkpoint_state=lambda: list(seen), **kw)
            loads_whole = list(loads)

            class Stop(Exception):
                pass

            def stop_at_24(m, s):
                if s == 24:
                    raise Stop()          # before the step-24 checkpoint is written: the run resumes from step 16
            loads.clear()
            with self.assertRaises(Stop):
                GT.train(fresh(), Memory(), ops, checkpoint=Path(tmp) / "b.ckpt", on_checkpoint=stop_at_24,
                         checkpoint_state=lambda: "kept", **kw)
            got = []
            loads.clear()
            resumed = GT.train(fresh(), Memory(), ops, checkpoint=Path(tmp) / "b.ckpt", resume=True,
                               on_resume=got.append, **kw)
        self.assertEqual(got, ["kept"])
        self.assertEqual(loads[1], (whole[16]["config"], 2))     # the interrupted visit 2 (steps 12-17) is rebuilt
        self.assertEqual(loads[2:], [x for x in loads_whole if x[1] >= 3])
        self.assertEqual([(h["step"], h["config"], h["visit"]) for h in resumed],
                         [(h["step"], h["config"], h["visit"]) for h in whole])
        for a, b in zip(resumed[16:], whole[16:]):
            self.assertAlmostEqual(a["loss"], b["loss"], delta=1e-4 * max(1., abs(b["loss"])))
            self.assertAlmostEqual(a["lr"], b["lr"], places=12)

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
