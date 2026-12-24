"""Generator with pose-independent factors (WL145): linearity, sign, locality of the factors, the relation's averages."""
import math
import unittest

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator, Relation, SenderEndpoints
from coflo.transport.records import CouplingRecords

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rectangle(name, shift, angle=0.):
    c, s = math.cos(angle), math.sin(angle)
    m = [c, -s, 0, shift[0], s, c, 0, shift[1], 0, 0, 1, shift[2], 0, 0, 0, 1]
    return SurfaceSpec(name, "rect", tuple(float(v) for v in m), 1.0)


def carrier(shift=(0., 0., 2.), angle=0.):
    return SurfaceCarrier([rectangle("a", (0., 0., 0.)), rectangle("b", shift, angle)], device=DEV)


class PersistentGeneratorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.car = carrier()
        self.records = CouplingRecords(self.car, 8, 11)
        n = self.records.count
        gen = torch.Generator(device=DEV).manual_seed(5)
        self.records.patch[:] = torch.randint(-1, self.car.NP, (n,), generator=gen, device=DEV).to(torch.int32)
        self.records.bin[:] = torch.randint(0, self.car.NB, (n,), generator=gen, device=DEV).to(torch.uint8)
        self.records.q[:] = torch.rand((n, 4), generator=gen, device=DEV)
        self.sender = SenderEndpoints(self.records)
        self.relation = Relation.of(self.sender, self.records)
        self.response = torch.rand((self.car.NP, 16), device=DEV)
        self.geo = LocalGeometry(self.car, self.response)
        self.net = PersistentGenerator(token=32, rounds=2, K=4).to(DEV)
        self.moments = torch.rand((self.car.NP, self.car.NB, 5, 3), device=DEV)
        self.patches = torch.arange(self.car.NP, device=DEV)

    def test_linear_and_nonnegative_in_the_source(self):
        with torch.no_grad():
            run = lambda m: self.net(self.geo, self.relation, m, self.patches)
            a, b = run(self.moments), run(self.moments.flip(0))
            both = run(2 * self.moments + self.moments.flip(0))
            self.assertGreaterEqual(float(a.min()), 0.)
            self.assertEqual(float(run(0 * self.moments).abs().max()), 0.)
            self.assertLess(float((both - 2 * a - b).norm() / both.norm()), 1e-5)

    def test_factors_do_not_depend_on_the_pose(self):
        with torch.no_grad():
            f = self.net.factors(self.geo)
            g = self.net.factors(LocalGeometry(carrier((.7, -.3, 1.4), .9), self.response))
        for k in f:
            self.assertTrue(torch.equal(f[k], g[k]), k)

    def test_local_inputs_of_rotated_primitives_are_bit_equal(self):
        def scene(seed):
            gen = torch.Generator().manual_seed(seed)
            specs = []
            for name, kind, size in (("s", "sphere", (.47,) * 3), ("b", "box", (.35, .21, .64)), ("r", "rect", (1.3, .7, 1.))):
                q, r = torch.linalg.qr(torch.randn((3, 3), generator=gen, dtype=torch.float64))
                q = q * torch.sign(torch.diagonal(r))
                q[:, 0] *= torch.sign(torch.linalg.det(q))
                m = torch.eye(4, dtype=torch.float64)
                m[:3, :3], m[:3, 3] = q @ torch.diag(torch.tensor(size, dtype=torch.float64)), torch.randn(3, generator=gen)
                specs.append(SurfaceSpec(name, kind, tuple(m.reshape(-1).tolist()), .4))
            car = SurfaceCarrier(specs, device=DEV)
            return car, LocalGeometry(car, torch.zeros((car.NP, 16), device=DEV))
        car, first = scene(0)
        torch.testing.assert_close(first.area.double(), car.patch_area, rtol=1e-6, atol=0)
        for seed in range(1, 40):
            other = scene(seed)[1]
            for k in ("x", "area", "bin_local", "share"):
                self.assertTrue(torch.equal(getattr(first, k), getattr(other, k)), (seed, k))

    def test_relation_averages_against_a_loop(self):
        O = torch.rand((self.car.NP * self.car.NB, 3, 4), device=DEV)
        fine, full = self.relation.gather(O), self.relation.gather_full(O, self.patches)
        # the angular nodes of a bin sum to its spatial nodes, weighted by the senders' mass
        s = self.sender
        both = (full * s.full_mass.view(s.P, s.NB, 1, 16)).view(s.P * s.NB, 3, 4, 4).sum(-1)
        torch.testing.assert_close(both, fine * s.mass[:, None], rtol=1e-4, atol=1e-5)
        cell = 1 * s.NB + 37
        index = torch.arange(self.records.count, device=DEV)
        patch, bins, q = self.records.sender(index)
        num, den = torch.zeros(3, 4, device=DEV), torch.zeros(4, device=DEV)
        hats = lambda u, v: torch.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v)).float()
        for i in index[(patch * s.NB + bins) == cell].tolist():
            w = hats(q[i, 0], q[i, 1])
            den += w
            if self.records.patch[i] >= 0:
                row = int(self.records.patch[i]) * s.NB + int(self.records.bin[i])
                num += (O[row] @ hats(self.records.q[i, 0], self.records.q[i, 1]))[:, None] * w
        torch.testing.assert_close(fine[cell], num / den, rtol=1e-4, atol=1e-6)

    def test_subset_of_patches(self):
        with torch.no_grad():
            whole = self.net(self.geo, self.relation, self.moments, self.patches)
            some = self.patches[[5, 1]]
            torch.testing.assert_close(self.net(self.geo, self.relation, self.moments, some), whole[some], rtol=1e-5, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
