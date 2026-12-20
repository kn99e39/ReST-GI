"""Focused tests for the medium operator machinery (WL139 Phase B2c)."""

import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    from tests.test_coflo_transport_b1 import Box
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.transport.field import FunctionalField
    from coflo.transport.medium import MediumOperator, ScatterKernel


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestMediumScatter(unittest.TestCase):
    """The scattered term on boundary addresses; one box wall stands in for a medium boundary (the term needs no
    medium, only addresses and a kernel)."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(0)
        cls.kernel = ScatterKernel(hidden=32, modes=4).cuda()
        with torch.no_grad():
            cls.kernel.pair[-1].weight[3:].mul_(30.)             # strong within-address terms: g near +-1/2
            cls.kernel.pair[-1].bias[:3].fill_(-4.)
        cls.op = MediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0)

    def incident(self, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        f = FunctionalField(self.car, 7, 7)
        f.values.copy_(torch.rand(f.values.shape, generator=g, device="cuda", dtype=f.values.dtype)
                       * (torch.rand(f.values.shape[:1] + (1,) * (f.values.dim() - 1), generator=g, device="cuda") < .3))
        return f

    def scatter(self, f):
        return self.op.scattered(f, FunctionalField(self.car, 5, 11)).values

    def test_profiles_are_distributions(self):
        with torch.no_grad():
            p = self.kernel.profiles(torch.randn(64, 9, device="cuda"))
        self.assertGreaterEqual(float(p.min()), 0.)
        self.assertLess(float((p.sum(-1) - 1).abs().max()), 1e-5)

    def test_scattered_term_is_linear_non_negative_and_local(self):
        f1, f2 = self.incident(1), self.incident(2)
        f12 = FunctionalField(self.car, 7, 7)
        f12.values.copy_(f1.values + 2 * f2.values)
        with torch.no_grad():
            o1, o2, o12 = self.scatter(f1), self.scatter(f2), self.scatter(f12)
            zero = self.scatter(FunctionalField(self.car, 7, 7))
        self.assertGreaterEqual(float(o1.min()), 0.)                        # g in (-1/2, 1/2): non-negative
        self.assertGreater(float(o1.sum()), 0.)
        self.assertEqual(float(zero.abs().max()), 0.)
        self.assertLess(float((o12 - o1 - 2 * o2).abs().max() / o12.abs().max()), 1e-5)
        other = torch.ones(self.car.NP, dtype=torch.bool, device="cuda")
        other[self.op.patches] = False
        NB = self.car.NB
        self.assertEqual(float(o1.view(self.car.NP, -1)[other].abs().max()), 0.)   # writes only boundary addresses
        f_out = FunctionalField(self.car, 7, 7)                              # ignores incident flux off the boundary
        f_out.values.view(self.car.NP, -1)[other] = f1.values.view(self.car.NP, -1)[other]
        with torch.no_grad():
            self.assertEqual(float(self.scatter(f_out).abs().max()), 0.)
        self.assertEqual(self.op.A, len(self.op.patches) * NB)


if __name__ == "__main__":
    unittest.main()
