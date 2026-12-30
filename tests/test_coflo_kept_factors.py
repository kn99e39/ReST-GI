"""The generator's factors kept from build to build (coflo.transport.kept_factors): the state from kept and new factors against the one the
generator gives, what an edit makes again, and that nothing stale is used unnoticed."""
import math
import unittest

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.generator import GlobalGenerator
from coflo.transport.kept_factors import KeptFactors, keeps_factors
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

    def place(self, centre, turn=0.):
        """The ball's centre, and a turn of the cube about the vertical through its own centre."""
        c, s, cube = math.cos(turn), math.sin(turn), torch.as_tensor(CUBE, dtype=torch.float64).clone()
        cube[:3, :3] = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=cube.dtype, device=cube.device) @ cube[:3, :3]
        self.car.set_pose("ball", torch.as_tensor(pose(.3, centre)))
        self.car.set_pose("cube", cube)
        self.coupling.update()

    def geometry(self):
        return self.coupling.patch_geometry(self.features, FRAME)

    def with_tokens(self, tokens, bins=None):
        """The generator with these tokens in place of its own; bins: others for the factors of the direction bins (c, a). What mixing kept and new factors
        has to give."""
        net = GlobalGenerator().to("cuda").eval()
        net.load_state_dict(self.net.state_dict())
        net.tokens = lambda geo: tokens
        if bins is not None:
            own = net._tb
            net._tb = lambda t, geo, patches=None: own(bins, geo, patches)
        return net

    def close(self, got, want, rtol=3e-5):
        scale = float(want.values.abs().max())
        self.assertGreater(scale, 0.)
        torch.testing.assert_close(got.flat, want.flat, rtol=0, atol=rtol * float(want.flat.abs().max()))
        for a, b in zip(got.held, want.held):
            torch.testing.assert_close(a, b, rtol=0, atol=rtol * float(b.abs().max()))

    def test_the_first_state_is_the_generator_s(self):
        self.assertGreater(len(self.states.split.lobed_patches), 0)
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

    @torch.no_grad()
    def test_an_edit_makes_those_factors_again_that_no_longer_hold(self):
        before = self.net.tokens(self.geometry())
        change = lambda now: torch.linalg.vector_norm(now - before, dim=1) / torch.linalg.vector_norm(before, dim=1)
        self.place((.35, .3, .9))
        far = change(self.net.tokens(self.geometry()))
        for some in (far[~self.ball], far[self.ball]):                          # half of the standing patches are within, then half of the moved ones
            tolerance = float(torch.sort(some)[0][len(some) // 2 - 1:len(some) // 2 + 1].mean())      # between two patches: neither of them is at the edge
            self.place(BALL)
            kept = KeptFactors(self.net, self.states, tolerance)
            kept.incident(self.geometry(), self.source)
            self.place((.35, .3, .9))
            now = self.net.tokens(self.geometry())
            old = change(now) > tolerance
            self.assertTrue(0 < int(old.sum()) < self.car.NP)
            got = kept.incident(self.geometry(), self.source)
            want = self.states.global_incident(self.with_tokens(now, torch.where(old[:, None], now, before)), self.geometry(), self.source)
            self.close(got, want)
        self.assertTrue(0 < int(old[self.ball].sum()) < int(self.ball.sum()))   # a moved patch is judged like any other
        told = kept.report()
        self.assertEqual(told["renewed"], int(old.sum()))
        self.assertLessEqual(told["largest_change"], tolerance)
        self.assertGreater(told["largest_change"], .5 * tolerance)
        kept.incident(self.geometry(), self.source)                             # the same pose again: the report still tells how stale the kept ones are
        self.assertEqual(kept.report(), dict(told, renewed=0))

    @torch.no_grad()
    def test_what_is_asked_ahead_in_its_own_stream_is_the_same(self):
        """Edits one after the other, asked ahead of the state or not, with a stream of its own or without: the same factors are made again, and the states are the same."""
        ways = [KeptFactors(self.net, self.states, tolerance=.1) for _ in range(3)]
        ways[0].beside = False
        for k in range(6):
            self.place((.5 - .06 * k, .4 - .04 * k, .9), .03 * k)
            geometry = self.geometry()
            ways[2].ahead(geometry).ahead(geometry, self.source)
            want, *others = [w.incident(geometry, self.source) for w in ways]
            for w, got in zip(ways[1:], others):
                self.assertEqual(w.renewed, ways[0].renewed)
                self.close(got, want, 1e-6)
        self.assertGreater(ways[0].renewed, 0)

    @torch.no_grad()
    def test_a_patch_that_has_turned_loses_the_factors_of_its_directions(self):
        net = self.with_tokens(self.net.tokens(self.geometry()))                # tokens that would not tell
        cube, angle = self.car.patch_surface == self.car.index["cube"], .2
        for tolerance, renewed in ((1.05 * angle, 0), (.95 * angle, int(cube.sum()))):
            self.place(BALL)
            kept = KeptFactors(net, self.states, tolerance).follow(self.geometry())
            self.place(BALL, angle)
            got = kept.incident(self.geometry(), self.source)
            self.assertEqual(kept.renewed, renewed)
        self.close(got, self.states.global_incident(net, self.geometry(), self.source))

    def test_without_a_tolerance_the_state_is_the_generator_s_after_every_edit(self):
        kept = KeptFactors(self.net, self.states, tolerance=0.)
        for centre, turn in ((BALL, 0.), ((.4, .4, .9), 0.), ((.4, .2, 1.1), .3)):
            self.place(centre, turn)
            want = self.states.global_incident(self.net, self.geometry(), self.source)
            self.close(kept.incident(self.geometry(), self.source), want)

    @torch.no_grad()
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
        self.assertGreater(renewed, 0)                                          # some were made again on the way

    def test_a_generator_without_tokens_of_its_patches_is_refused(self):
        with self.assertRaises(ValueError):
            KeptFactors(PersistentGenerator(token=32, rounds=2, K=4).to("cuda"), self.states)
        seeing = GlobalGenerator()                                              # one whose factors also read what every direction bin sees
        seeing.sight = 8
        self.assertTrue(keeps_factors(GlobalGenerator()))
        self.assertFalse(keeps_factors(seeing))


if __name__ == "__main__":
    unittest.main()
