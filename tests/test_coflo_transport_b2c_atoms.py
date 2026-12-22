"""Focused tests for the atom-level medium scatter term (WL139A design decision 2)."""

import unittest

import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    from tests.test_coflo_transport_b1 import Box
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.transport.field import FunctionalField
    from coflo.transport.medium import AtomMediumOperator, AtomScatterKernel, atom_features


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatter(unittest.TestCase):
    """The sampled scattered term; one box wall stands in for a medium boundary (the term needs no medium, only
    boundary patches and a kernel). Heads get random weights so that every stage is non-uniform and channel
    dependent."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(0)
        cls.kernel = AtomScatterKernel(nb=cls.car.NB, hidden=32, patch_hidden=16).cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node):
                head[-1].weight.normal_(0, .5)
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096)

    def incident(self, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        f = FunctionalField(self.car, 7, 7)
        f.values.copy_(torch.rand(f.values.shape, generator=g, device="cuda", dtype=f.values.dtype)
                       * (torch.rand(f.values.shape[:1] + (1,) * (f.values.dim() - 1), generator=g, device="cuda") < .3))
        return f

    def scatter(self, f, launches=2, packets=1 << 16, seed=5):
        out = FunctionalField(self.car, 5, 11)
        self.op(f, out, adapter=None, launches=launches, packets=packets, seed=seed, terms=("scattered",))
        return out.values

    def test_non_negative_boundary_only_and_zero_for_no_flux(self):
        o = self.scatter(self.incident(1))
        self.assertGreaterEqual(float(o.min()), 0.)
        self.assertGreater(float(o.sum()), 0.)
        other = torch.ones(self.car.NP, dtype=torch.bool, device="cuda")
        other[self.op.patches] = False
        self.assertEqual(float(o.view(self.car.NP, -1)[other].abs().max()), 0.)
        self.assertEqual(float(self.scatter(FunctionalField(self.car, 7, 7)).abs().max()), 0.)
        f_out = FunctionalField(self.car, 7, 7)                              # ignores incident flux off the boundary
        f_out.values.view(self.car.NP, -1)[other] = self.incident(1).values.view(self.car.NP, -1)[other]
        self.assertEqual(float(self.scatter(f_out).abs().max()), 0.)

    def test_channel_totals_and_exit_patches_are_unbiased(self):
        """One atom repeated: the sampled deposits per exit patch and channel match alpha_c p_c(patch) in expectation
        (the channel-mean proposal with weights p_c / p_mean)."""
        car, k = self.car, self.kernel
        patch = self.op.patches[:1].repeat(1 << 20)
        bins = torch.full_like(patch, 5)
        q = torch.full((len(patch), 4), .3, dtype=torch.float64, device="cuda")
        point, nrm, w = car.rays(patch, bins, q)
        fa = atom_features(point, nrm, w, np.eye(4))
        out = FunctionalField(car, 5, 11)
        gen = torch.Generator(device="cuda").manual_seed(3)
        flux = torch.ones(len(patch), 3, dtype=torch.float64, device="cuda") / len(patch)
        if self.op.address_product:
            acc = self.op.new_accumulator()
            self.op._scattered(fa, flux, out, 1, gen, acc)
            self.op.flush(acc, out)
        else:
            self.op._scattered(fa, flux, out, 1, gen)
        got = out.values.view(car.NP, -1, 3)[self.op.patches].sum(1)        # [m, 3]
        with torch.no_grad():
            want = k.albedo(fa[:1])[0] * k.patch_logp(fa[:1], self.op.table)[0].exp()
        rel = (got - want.to(got.dtype)).abs().sum() / want.sum()
        self.assertLess(float(rel), 0.02)
        self.assertLess(float((got.sum(0) / want.sum(0).to(got.dtype) - 1).abs().max()), 0.01)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatterAutoregressive(TestAtomMediumScatter):
    """The same properties with the exit angular distribution conditioned on the exit spatial position."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(1)
        cls.kernel = AtomScatterKernel(nb=cls.car.NB, hidden=32, patch_hidden=16, fourier=2, scale=.5,
                                       angular_given_spatial=True).cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node, cls.kernel.ang):
                head[-1].weight.normal_(0, .5)
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096)



@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatterExitAngular(TestAtomMediumScatter):
    """The same properties with the exit angular distribution conditioned on the exit address and position only."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(2)
        cls.kernel = AtomScatterKernel(nb=cls.car.NB, hidden=32, patch_hidden=16, angular_given_spatial="exit").cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node, cls.kernel.ang):
                head[-1].weight.normal_(0, .5)
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096)



@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatterExitPairAngular(TestAtomMediumScatter):
    """The same properties with the exit angular distribution conditioned on the exit features and the atom's pair
    features."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(3)
        cls.kernel = AtomScatterKernel(nb=cls.car.NB, hidden=32, patch_hidden=16, fourier=2, scale=0.5,
                                       angular_given_spatial="exit_pair").cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node, cls.kernel.ang):
                head[-1].weight.normal_(0, .5)
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096)



@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatterFineSpatial(TestAtomMediumScatter):
    """The same properties with a continuous exit position (fine cells) and the exit-conditioned angular head."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.car = SurfaceCarrier(cls.box.specs, device="cuda")
        torch.manual_seed(4)
        cls.kernel = AtomScatterKernel(nb=cls.car.NB, hidden=32, patch_hidden=16, angular_given_spatial="exit",
                                       spatial_fine=8).cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node, cls.kernel.ang):
                head[-1].weight.normal_(0, .5)
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096)



@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestAtomMediumScatterAddressProduct(TestAtomMediumScatter):
    """The same properties with the per-address product deposit of a product-form kernel."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.op = AtomMediumOperator(cls.car, 0, cls.kernel, np.eye(4), 1.0, chunk=4096, address_product=True)


if __name__ == "__main__":
    unittest.main()
