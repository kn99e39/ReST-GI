"""The forms of the states from a budget in place of a price (coflo.transport.split_states.within, SplitResponse(budget=)): the budget is met and not exceeded, the count of a price brings that price's forms
back, ties are dealt out in a fixed order, no light and no pose enters, and without a budget everything is as before."""
import unittest
from types import SimpleNamespace

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

import tests.test_coflo_split_states as T
from coflo.transport.lobes import lobe, shorter
from coflo.transport.operator import AngularCompiler, SpatialWeights, rotation_operators
from coflo.transport.split_states import HOLDS, INCIDENT, PAIR, Rows, SplitResponse, mean_albedo, within, worth
from tests.test_coflo_exposure import set_pose
from tests.test_coflo_links import mesh_carrier, pose

DT = torch.float64


def toy():
    """A carrier as ``worth`` reads it: a mesh of twelve patches, four of them equal, and a rectangle of four; two responses with three forms each, all on the lower hull; one patch of the mesh does not choose."""
    area = torch.tensor([.2, 1., 1., 1., 1., .5, 2., 3., .05, .7, 1.5, .01, .6, .6, .6, .6], dtype=DT, device="cuda")
    car = SimpleNamespace(device="cuda", NP=16, patch_area=area, patch_surface=torch.tensor([0] * 12 + [1] * 4, device="cuda"),
                          specs=[SimpleNamespace(patch_size=1., kind="mesh"), SimpleNamespace(patch_size=2., kind="rect")])
    pinned = torch.full((12,), -1, dtype=torch.long, device="cuda")
    pinned[6] = 0
    groups = [(torch.arange(12, device="cuda"), .8, [.5, .1, .02], [1, 64, 256], pinned), (torch.arange(12, 16, device="cuda"), .5, [.4, .05, 0.], [1, 16, 100], torch.full((4,), -1, dtype=torch.long, device="cuda"))]
    shared = torch.zeros(16, dtype=torch.bool, device="cuda")
    shared[[2, 9]] = True
    return car, groups, Rows(torch.ones(16, dtype=torch.bool, device="cuda"), shared, torch.zeros(16, dtype=torch.bool, device="cuda"), 1234, 10 ** 9)


def priced(car, groups, price, holds=None):
    return [torch.where(g[4] >= 0, g[4], worth(car, g[0], g[1], g[2], g[3], price, holds=holds)) for g in groups]


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class WithinTest(unittest.TestCase):
    def test_a_budget_is_met_and_what_is_left_fits_nobody(self):
        car, groups, rows = toy()
        least, most = rows.held(groups, priced(car, groups, 1e9)), rows.held(groups, priced(car, groups, 0.))
        self.assertEqual(least, 1234 + PAIR * 16)
        before = -1
        for budget in [least, least + 1, *range(least + 500, most, 9973), most - 1, most, most + 10 ** 6]:
            picks, said = within(car, budget, groups, rows)
            held = rows.held(groups, picks)
            self.assertTrue(held == said["counted"] <= budget and held >= before)
            self.assertEqual(int(picks[0][6]), 0)                                                       # the one that does not choose
            self.assertEqual(len(set(picks[1].tolist())), 1)                                            # an analytic surface holds one form
            for g, pick in enumerate(picks):                                                            # nobody's next form fits into what is left (all forms are on the hull here)
                choosers = [[i] for i in range(12) if i != 6] if g == 0 else [[0, 1, 2, 3]]
                for mine in choosers:
                    if int(pick[mine[0]]) < 2:
                        more = [p.clone() for p in picks]
                        more[g][mine] += 1
                        self.assertGreater(rows.held(groups, more), budget)
            again, _ = within(car, budget, groups, rows)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(picks, again)))
            before = held
        self.assertEqual(before, most)
        with self.assertRaises(ValueError):
            within(car, least - 1, groups, rows)

    def test_the_count_of_a_price_brings_its_forms_back(self):
        car, groups, rows = toy()
        seen = set()
        for holds in (None, 0.):
            for price in (3e-3, 1e-3, 5e-4, 3e-4, 2e-4, 1e-4, 4e-5, 1e-5, 1e-6):
                want = priced(car, groups, price, holds)
                picks, said = within(car, rows.held(groups, want), groups, rows, holds)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(picks, want)), (holds, price))
                self.assertEqual((said["dealt"], said["counted"], said["budget"]), ([], rows.held(groups, want), rows.held(groups, want)))
                self.assertLessEqual(said["price"], price)
                seen.add((holds, tuple(want[0].tolist())))
        self.assertGreater(len(seen), 8)                                                                # (the prices gave many layouts)

    def test_equal_patches_are_dealt_in_the_order_of_the_carrier(self):
        """Patches 1 to 4 are equal: one price brings all four to their next form. A budget for two of them gives it to the first two, and says so."""
        car, groups, rows = toy()
        step = 1. * .8 * (.5 - .1) / (64 + HOLDS - 1)                                                   # the price at which a patch of area 1 takes 64 directions (nominal area 1)
        above, below = priced(car, groups, step * (1 + 1e-9)), priced(car, groups, step * (1 - 1e-9))
        self.assertEqual(([int(above[0][i]) for i in (1, 2, 3, 4)], [int(below[0][i]) for i in (1, 2, 3, 4)]), ([0] * 4, [1] * 4))
        self.assertEqual(rows.held(groups, below) - rows.held(groups, above), PAIR * (4 * 63 + 1))      # (patch 2 keeps its flux beside the directions: a diffuse response shares it)
        budget = rows.held(groups, above) + PAIR * (63 + 64) + 7
        picks, said = within(car, budget, groups, rows)
        self.assertEqual([int(picks[0][i]) for i in (1, 2, 3, 4)], [1, 1, 0, 0])
        self.assertEqual([(g, p, n, a, b) for g, p, n, a, b, _ in said["dealt"]], [(0, 1, 1, 1, 64), (0, 2, 1, 1, 64)])
        self.assertAlmostEqual(said["dealt"][0][5], step, delta=1e-12)
        self.assertEqual((said["counted"], said["at_price"]), (budget - 7, rows.held(groups, above)))
        self.assertAlmostEqual(said["price"] / step, 1., delta=1e-9)
        # one float less than the two need: the second, which keeps its flux beside, does not fit, and the third, whose step is smaller, does
        picks, said = within(car, budget - 8, groups, rows)
        self.assertEqual([int(picks[0][i]) for i in (1, 2, 3, 4)], [1, 0, 1, 0])
        self.assertGreaterEqual(said["refused"], 1)

    def test_the_nominal_area_does_not_matter_and_holds_does(self):
        car, groups, rows = toy()
        least, most = rows.held(groups, priced(car, groups, 1e9)), rows.held(groups, priced(car, groups, 0.))
        differ = 0
        for budget in range(least + 3000, most, 20011):
            picks, said = within(car, budget, groups, rows)
            car.specs[0].patch_size, car.specs[1].patch_size = 3., 7.
            other, there = within(car, budget, groups, rows)
            car.specs[0].patch_size, car.specs[1].patch_size = 1., 2.
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(picks, other)))
            self.assertAlmostEqual(there["price"] / said["price"], 1 / 9., delta=1e-9)
            plain, _ = within(car, budget, groups, rows, holds=0.)
            self.assertLessEqual(rows.held(groups, plain), budget)
            differ += not all(torch.equal(a, b) for a, b in zip(picks, plain))                          # (another order of the steps: other forms at most budgets)
        self.assertGreater(differ, 0)


def glossy_ball(car):
    """The floor and the ball (a mesh) glossy, group 1; the ceiling diffuse."""
    on = (car.patch_surface == car.index["floor"]) | (car.patch_surface == car.index["ball"])

    def group_scale(patch, q):
        p = car.rays(patch, torch.zeros_like(patch), q)[0]
        return torch.where(on[patch], 1, 0), torch.ones_like(p)
    return group_scale


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class BudgetedResponseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = car = mesh_carrier()
        torch.manual_seed(0)
        cls.ops = rotation_operators({0: T.diffuse(car, T.RHO[0]), 1: AngularCompiler(car.nz, car.nphi, 7, 11).compile([T.glossy], 256, seed=1)}, car)
        cls.spatial = SpatialWeights(car, 7, 5, glossy_ball(car), per_node=64, seed=2, stratified=True)
        cls.unseen = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        cls.unseen[torch.nonzero(car.patch_surface == car.index["ball"])[::3, 0]] = True

    def make(self, **how):
        return SplitResponse(self.car, self.ops, self.spatial, reduce=.1, **how)

    @staticmethod
    def kinds(r):
        return [(g, op.numbers, on.tolist()) for g, op, on in r.forms], {g: few.tolist() for g, (_, few) in r.plain.items()}

    def prices(self):
        """Prices at which the patches of the ball do not all hold the same."""
        some = [p for p in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 4e-5, 1e-5, 3e-6) if len({n for _, n, _ in self.kinds(self.make(price=p))[0]} | ({1} if self.make(price=p).plain else set())) > 1]
        self.assertGreater(len(some), 1)
        return some

    def test_without_a_budget_everything_is_as_before(self):
        """The forms of SplitResponse(price=) are those of the rule as it was written before there was a budget, and ``worth`` gives what it gave."""
        car, K = self.car, self.ops[1]
        whole = lobe(K, .1)
        forms = [(op, strayed) for op, strayed in shorter(K) if op.numbers < whole.numbers] + [(whole, 0.)]
        strayed, numbers = [s for _, s in forms], [op.numbers for op, _ in forms]
        for price in (*self.prices(), 0., 1e3):
            for unseen in (None, self.unseen):
                r = self.make(price=price, unseen=unseen)
                self.assertIsNone(r.budgeted)
                patches = torch.nonzero(torch.stack([on for _, _, on in r.forms] + [few for _, few in r.plain.values()]).any(0))[:, 0]
                cost = (car.patch_area[patches].to(DT) / min(float(s.patch_size) for s in car.specs) ** 2 * float(mean_albedo(K).mean()))[:, None] * torch.tensor(strayed, dtype=DT, device="cuda")[None] \
                    + price * torch.tensor([n + HOLDS * (n > 1) for n in numbers], dtype=DT, device="cuda")[None]
                pick = cost.argmin(1)
                for i, spec in enumerate(car.specs):
                    on = car.patch_surface[patches] == i
                    if spec.kind != "mesh" and bool(on.any()):
                        pick[on] = pick[on][torch.tensor(numbers, device="cuda")[pick[on]].argmax()]
                self.assertTrue(torch.equal(pick, worth(car, patches, mean_albedo(K).mean(), strayed, numbers, price)))
                self.assertTrue(torch.equal(pick, worth(car, patches, mean_albedo(K).mean(), strayed, numbers, price, holds=HOLDS)))
                if unseen is not None:
                    pick = torch.where(unseen[patches], 0, pick)
                held = torch.ones(car.NP, dtype=torch.long, device="cuda")
                for _, op, on in r.forms:
                    held[on] = op.numbers
                self.assertTrue(torch.equal(held[patches], torch.tensor(numbers, device="cuda")[pick]))
        with self.assertRaises(ValueError):
            self.make(price=1e-4, holds=0.)

    def test_a_budget_is_met_and_counted_as_the_states_hold(self):
        least, most = self.make(price=1e9).split.held(), self.make(price=0.).split.held()
        self.assertEqual(least, PAIR * self.car.NP)
        before = -1
        for budget in [least, *range(least + 777, most, (most - least) // 7), most, 2 * most]:
            for holds in (None, 0.):
                r = self.make(budget=budget, holds=holds)
                said = r.budgeted
                self.assertTrue(r.split.held() == said["held"] == said["counted"] == budget - said["left"] <= budget)
                self.assertEqual(self.kinds(self.make(budget=said["held"], holds=holds)), self.kinds(r))            # what it holds, as a budget, gives the same
            self.assertGreaterEqual(said["held"], before)
            before = said["held"]
        self.assertEqual(self.kinds(self.make(budget=2 * most)), self.kinds(self.make(price=0.)))
        with self.assertRaises(ValueError):
            self.make(budget=least - 1)

    def test_the_count_of_a_price_brings_its_forms_and_its_answers_back(self):
        x = T.SplitStatesTest.state(self, INCIDENT)
        for price in self.prices():
            for unseen in (None, self.unseen):
                a = self.make(price=price, unseen=unseen)
                b = self.make(budget=a.split.held(), unseen=unseen)
                self.assertEqual(self.kinds(a), self.kinds(b))
                self.assertEqual((b.budgeted["dealt"], b.budgeted["left"]), ([], 0))
                ya, yb = (r.respond(T.SplitStatesTest.split_state(self, r, x)) for r in (a, b))
                self.assertTrue(torch.equal(ya.flat, yb.flat) and all(torch.equal(p, q) for p, q in zip(ya.held, yb.held)))
                if unseen is not None:                                                                  # the chain surfaces hold their flux alone under a budget too
                    self.assertFalse(bool(unseen[b.split.lobed_patches].any()))

    def test_no_pose_enters(self):
        """The forms of a budget are the same wherever the ball is and however it is turned."""
        middle = self.make(price=self.prices()[len(self.prices()) // 2]).split.held()
        here = self.kinds(self.make(budget=middle + 12345))
        set_pose(self.car, "ball", pose(1., (-.3, .2, 1.1), T.TURN))
        try:
            self.assertEqual(self.kinds(self.make(budget=middle + 12345)), here)
        finally:
            set_pose(self.car, "ball", pose(1., (.1, 0., .9)))


if __name__ == "__main__":
    unittest.main()
