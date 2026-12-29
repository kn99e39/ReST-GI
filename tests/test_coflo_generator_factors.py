"""The factors of a Global generator by themselves (GlobalGenerator.factor_inputs, factors): the state put together from them is the generator's own, and a
patch whose inputs are as they were has the factors it had. No ray and no renderer (CPU)."""

import unittest

import torch

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.generator import GlobalGenerator, PatchGeometry


def scaled(t, s):
    return ((s, 0, 0, t[0]), (0, s, 0, t[1]), (0, 0, s, t[2]), (0, 0, 0, 1))


class GeneratorFactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = car = SurfaceCarrier([SurfaceSpec("floor", "rect", scaled((0, 0, 0), 1.), .5), SurfaceSpec("box", "box", scaled((0, 0, 1), .3), .3)], device="cpu")
        gen = torch.Generator().manual_seed(2)
        F = torch.rand((car.NP, car.NP), generator=gen)
        cls.F, cls.open, cls.response = F / F.sum(1, keepdim=True), torch.rand(car.NP, generator=gen), torch.rand((car.NP, 16), generator=gen)
        cls.reach = torch.randint(0, car.NP + 2, (car.NP, 16, car.NB), generator=gen)
        cls.moments = torch.rand((car.NP, car.NB, 5, 3), generator=gen) * (torch.rand((car.NP, car.NB, 1, 1), generator=gen) > .5)

    def geometry(self, sight, F=None, reach=None):
        return PatchGeometry(self.car, self.F if F is None else F, self.open, self.response, ((0., 0., .5), 2.), (self.reach if reach is None else reach) if sight else None)

    def model(self, sight):
        torch.manual_seed(3)
        m = GlobalGenerator(token=32, K=4, RHO=6, bin_embed=5, octaves=3, by_place=bool(sight), sight=sight)
        with torch.no_grad():
            m.log_scale.fill_(-.7)
            if sight:
                m.head_w[-1].weight.normal_(0., .5)         # places that take different parts
        return m

    def test_the_state_from_the_factors_is_the_generators_state(self):
        patches = torch.arange(self.car.NP)
        for sight in (0, 8):
            m, geo = self.model(sight), self.geometry(sight)
            inputs = m.factor_inputs(geo, chunk=7)
            self.assertEqual({len(x) for x in inputs.values()}, {self.car.NP})
            c, Q, P, a = (torch.cat(x) for x in zip(*(m.factors(inputs, geo, p) for p in patches.split(5))))
            for x in (c, Q, P, a):
                self.assertGreaterEqual(float(x.min()), 0.)
            u = torch.einsum("pbckr,pbrc->pck", c, self.moments)
            z = torch.einsum("pckr,cr->pck", P, torch.einsum("pcrk,pck->cr", Q, u))
            E = torch.einsum("pbcr,rn->pbnc", torch.einsum("pbcrk,pck->pbcr", a, z), m.modes())
            with torch.no_grad():
                torch.testing.assert_close(E, m(geo, self.moments, patches), rtol=1e-5, atol=0.)

    def test_what_a_patch_sees_is_an_input_beside_its_token(self):
        """Another patch in one bin of patch 3: its token stays (F is the same), its inputs do not, and no other patch's factors change."""
        m, geo = self.model(8), self.geometry(8)
        reach = self.reach.clone()
        reach[3, :, 5] = (reach[3, :, 5] + 1) % self.car.NP
        after = self.geometry(8, reach=reach)
        a, b = m.factor_inputs(geo), m.factor_inputs(after)
        torch.testing.assert_close(b["token"], a["token"], rtol=0., atol=0.)
        for name in ("by_bin", "by_place"):
            changed = torch.nonzero((a[name] != b[name]).flatten(1).any(1))[:, 0].tolist()
            self.assertEqual(changed, [3], name)
        self.assertEqual(torch.nonzero((a["by_bin"] != b["by_bin"]).any(2)).tolist(), [[3, 5]])
        patches = torch.arange(self.car.NP)
        for k, (x, y) in enumerate(zip(m.factors(a, geo, patches), m.factors(b, after, patches))):
            changed = torch.nonzero((x != y).flatten(1).any(1))[:, 0].tolist()
            self.assertEqual(changed, [3] if k == 3 else [], "cQPa"[k])


if __name__ == "__main__":
    unittest.main()
