"""Surface carrier addressing and functional field measures."""

import math
import unittest

import torch

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import AddressField, FunctionalField


def translate_scale(t, s):
    return ((s, 0, 0, t[0]), (0, s, 0, t[1]), (0, 0, s, t[2]), (0, 0, 0, 1))


def rotation_z(angle, t, scale=1.0):
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    return ((c, -s, 0, t[0]), (s, c, 0, t[1]), (0, 0, scale, t[2]), (0, 0, 0, 1))


class SurfaceCarrierTests(unittest.TestCase):
    def setUp(self):
        self.specs = [SurfaceSpec("floor", "rect", translate_scale((0, 0, 0), 2.0), .5),
                      SurfaceSpec("box", "box", translate_scale((0, 0, 1), .3), .2),
                      SurfaceSpec("ball", "sphere", translate_scale((1, 1, .5), .4), .3)]
        self.carrier = SurfaceCarrier(self.specs, device="cpu")
        self.gen = torch.Generator().manual_seed(7)

    def random_addresses(self, n):
        c = self.carrier
        patch = torch.randint(0, c.NP, (n,), generator=self.gen)
        bins = torch.randint(0, c.NB, (n,), generator=self.gen)
        q = torch.rand((n, 4), generator=self.gen, dtype=torch.float64) * .98 + .01
        return patch, bins, q

    def test_round_trip_and_area(self):
        c = self.carrier
        patch, bins, q = self.random_addresses(4096)
        p, n, w = c.rays(patch, bins, q)
        surface = c.patch_surface[patch]
        patch2, bins2, q2, cos = c.address(surface, p, w)
        self.assertTrue(torch.equal(patch, patch2))
        self.assertTrue(torch.equal(bins, bins2))
        torch.testing.assert_close(q, q2, atol=1e-9, rtol=0)
        self.assertAlmostEqual(float(c.patch_area[c.patch_surface == 0].sum()), 16.0, places=9)
        self.assertAlmostEqual(float(c.patch_area[c.patch_surface == 1].sum()), 6 * .6 ** 2, places=9)
        self.assertAlmostEqual(float(c.patch_area[c.patch_surface == 2].sum()), 4 * math.pi * .16, places=9)

    def test_rigid_edit_preserves_addresses(self):
        c = self.carrier
        patch, bins, q = self.random_addresses(2048)
        before = c.rays(patch, bins, q)
        c.set_pose("box", rotation_z(.7, (2, -1, 1), .3))
        c.set_pose("ball", rotation_z(-.3, (-1, 2, .5), .4))
        after = c.rays(patch, bins, q)
        surface = c.patch_surface[patch]
        patch2, bins2, q2, _ = c.address(surface, after[0], after[2])
        self.assertTrue(torch.equal(patch, patch2) and torch.equal(bins, bins2))
        torch.testing.assert_close(q, q2, atol=1e-9, rtol=0)
        moved = surface == 1
        self.assertGreater(float((before[0][moved] - after[0][moved]).abs().max()), .1)
        with self.assertRaises(ValueError):
            c.set_pose("box", translate_scale((0, 0, 1), .5))

    def test_field_flux_and_density_measure(self):
        c = self.carrier
        patch, bins, q = self.random_addresses(20000)
        flux = torch.rand((len(patch), 3), generator=self.gen, dtype=torch.float64)
        for field in (AddressField(c, dtype=torch.float64), FunctionalField(c, 3, 3, dtype=torch.float64)):
            field.add(patch, bins, q, flux)
            torch.testing.assert_close(field.total(), flux.sum(0))
            # Monte Carlo integral of radiance over area x projected solid angle recovers the stored flux.
            n = 400000
            pp, bb, qq = (torch.randint(0, c.NP, (n,), generator=self.gen),
                          torch.randint(0, c.NB, (n,), generator=self.gen),
                          torch.rand((n, 4), generator=self.gen, dtype=torch.float64))
            measure = c.patch_area[pp] * c.bin_projected[bb] * c.NP * c.NB
            estimate = (field.radiance(pp, bb, qq) * measure[:, None]).mean(0)
            torch.testing.assert_close(estimate, flux.sum(0), rtol=.03, atol=0)
            draw = field.sample(50000, self.gen)
            torch.testing.assert_close(draw[3].sum(), flux.sum(), rtol=1e-9, atol=0)


if __name__ == "__main__":
    unittest.main()
