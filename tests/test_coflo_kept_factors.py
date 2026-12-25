"""The generator's factors kept from build to build (coflo.transport.kept_factors): the state from kept and new factors against the one the
generator gives, what an edit makes again, and that nothing stale is used unnoticed."""
import unittest

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.generator import GlobalGenerator
from coflo.transport.kept_factors import KeptFactors
from coflo.transport.link_coupling import LinkCoupling
from coflo.transport.links_kernels import KernelLinkRelation
from coflo.transport.operator import AngularCompiler, SpatialWeights, rotation_operators
from coflo.transport.persistent_generator import PersistentGenerator
from coflo.transport.split_states import SplitResponse
from tests.test_coflo_links import CFG, CUBE, FLIP, pose
from tests.test_coflo_split_states import RHO, diffuse, glossy, materials, reading_points

BALL, FRAME = (.5, .4, .9), ((0., 0., 1.), 1.)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class KeptFactorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        cls.car = car = SurfaceCarrier([
            spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
            spec("cube", "box", CUBE, .3), spec("ball", "sphere", pose(.3, BALL), .3)], device="cuda")
        torch.manual_seed(0)
        lobe = AngularCompiler(car.nz, car.nphi, 7, 11).compile([glossy], 64, seed=1)
        ops = rotation_operators({0: diffuse(car, RHO[0]), 1: lobe, 2: diffuse(car, RHO[2])}, car)
        cls.states = SplitResponse(car, ops, SpatialWeights(car, 7, 5, materials(car), per_node=16, seed=2, stratified=True))
        cls.coupling = LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG))
        cls.features = torch.rand((car.NP, 16), device="cuda", generator=torch.Generator(device="cuda").manual_seed(4))
        cls.net = GlobalGenerator().to("cuda").eval()
        cls.net.log_scale.data.fill_(.7)
        cls.source = cls.states.incident(moments=True)
        patch, bins, q = reading_points(car, 50000)
        cls.source.add(patch, bins, q, torch.rand((len(patch), 3), device="cuda", generator=torch.Generator(device="cuda").manual_seed(5)))
        cls.ball = car.patch_surface == car.index["ball"]

    def tearDown(self):
        self.place(BALL)

    def place(self, centre):
        self.car.set_pose("ball", torch.as_tensor(pose(.3, centre)))
        self.coupling.update()

    def geometry(self):
        return self.coupling.patch_geometry(self.features, FRAME)

    def with_tokens(self, tokens):
        """The generator with these tokens in place of its own: what mixing kept and new factors has to give."""
        net = GlobalGenerator().to("cuda").eval()
        net.load_state_dict(self.net.state_dict())
        net.tokens = lambda geo: tokens
        return net

    def close(self, got, want, rtol=2e-5):
        scale = float(want.values.abs().max())
        self.assertGreater(scale, 0.)
        torch.testing.assert_close(got.flat, want.flat, rtol=0, atol=rtol * float(want.flat.abs().max()))
        torch.testing.assert_close(got.full.values, want.full.values, rtol=0, atol=rtol * float(want.full.values.abs().max()))

    def test_the_first_state_is_the_generator_s(self):
        self.assertGreater(len(self.states.split.full_patches), 0)
        want = self.states.global_incident(self.net, self.geometry(), self.source)
        kept = KeptFactors(self.net, self.states, chunk=100)
        self.close(self.states.global_incident(kept, self.geometry(), self.source), want)
        self.assertEqual(kept.report(), dict(patches=self.car.NP, renewed=self.car.NP, largest_change=0., mean_change=0.))

    def test_patches_named_as_zero(self):
        net = self.with_tokens(None)
        del net.tokens
        net.zero_patches = self.ball
        want = self.states.global_incident(net, self.geometry(), self.source)
        got = KeptFactors(net, self.states).incident(self.geometry(), self.source)
        self.close(got, want)
        self.assertEqual(float(got.marginal(torch.nonzero(self.ball)[:, 0]).abs().max()), 0.)

    def test_an_unchanged_relation_keeps_every_factor_exactly(self):
        kept, geometry = KeptFactors(self.net, self.states), self.geometry()
        first = kept.incident(geometry, self.source)
        self.coupling.update()                                                  # nothing has moved
        self.assertIs(self.geometry(), geometry)
        again = kept.incident(self.geometry(), self.source)
        self.assertEqual(kept.renewed, 0)
        self.assertTrue(torch.equal(first.values, again.values))

    def test_an_edit_makes_those_factors_again_whose_inputs_have_changed(self):
        before = self.net.tokens(self.geometry())
        change = lambda now: torch.linalg.vector_norm(now - before, dim=1) / torch.linalg.vector_norm(before, dim=1)
        self.place((.35, .3, .9))
        far = change(self.net.tokens(self.geometry()))
        tolerance = float(far[~self.ball].median())                             # half of the standing patches are within
        self.place(BALL)
        kept = KeptFactors(self.net, self.states, tolerance)
        kept.incident(self.geometry(), self.source)
        self.place((.35, .3, .9))
        now = self.net.tokens(self.geometry())
        old = self.ball | (change(now) > tolerance)
        self.assertLess(int(old.sum()), self.car.NP)
        self.assertGreater(int(old.sum()), int(self.ball.sum()))
        got = kept.incident(self.geometry(), self.source)
        want = self.states.global_incident(self.with_tokens(torch.where(old[:, None], now, before)), self.geometry(), self.source)
        self.close(got, want)
        told = kept.report()
        self.assertEqual(told["renewed"], int(old.sum()))
        self.assertLessEqual(told["largest_change"], tolerance)
        self.assertGreater(told["largest_change"], .5 * tolerance)
        kept.incident(self.geometry(), self.source)                             # the same pose again: the report still tells how stale the kept ones are
        self.assertEqual(kept.report(), dict(told, renewed=0))

    def test_without_a_tolerance_the_state_is_the_generator_s_after_every_edit(self):
        kept = KeptFactors(self.net, self.states, tolerance=0.)
        for centre in (BALL, (.4, .4, .9), (.4, .2, 1.1)):
            self.place(centre)
            want = self.states.global_incident(self.net, self.geometry(), self.source)
            self.close(kept.incident(self.geometry(), self.source), want)

    def test_small_edits_do_not_add_up_unnoticed(self):
        kept, tolerance, renewed = KeptFactors(self.net, self.states, tolerance=.02), .02, 0
        kept.incident(self.geometry(), self.source)
        for k in range(1, 13):
            self.place((.5 - .04 * k, .4 - .03 * k, .9))
            kept.follow(self.geometry())
            now = self.net.tokens(self.geometry())
            off = torch.linalg.vector_norm(now - kept.token, dim=1) / torch.linalg.vector_norm(kept.token, dim=1)
            self.assertLessEqual(float(off.max()), tolerance)
            renewed += kept.renewed
        self.assertGreater(renewed, 12 * int(self.ball.sum()))                  # standing patches were made again on the way

    def test_a_generator_without_tokens_of_its_patches_is_refused(self):
        with self.assertRaises(ValueError):
            KeptFactors(PersistentGenerator(token=32, rounds=2, K=4).to("cuda"), self.states)


if __name__ == "__main__":
    unittest.main()
