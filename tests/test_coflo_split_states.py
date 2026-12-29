"""States that keep the direction only as far as a response uses it (coflo.transport.split_states) and the coupling kernel on
them (coflo.transport.coupling_kernel): every step, and the composition as a whole, against the dense states."""
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.training.global_training import global_incident
from coflo.transport.compose import coflo_total, explicit_total
from coflo.transport.coupling_kernel import entry_rows
from coflo.transport.exposure import Exposure
from coflo.transport.field import FunctionalField
from coflo.transport.generator import GlobalGenerator
from coflo.transport.link_coupling import LinkCoupling, scene_coupling
from coflo.transport.links_kernels import KernelLinkRelation
from coflo.transport.lobes import Columns, Mirror, node_shares, shorter
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.operator import AngularCompiler, RotationOperator, SpatialWeights, apply_response, rotation_operators
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator
from coflo.transport import split_states
from coflo.transport.split_states import HOLDS, INCIDENT, OUTGOING, SplitField, SplitResponse, StateSplit, mean_albedo, run, smallest_patches, worth
from tests.test_coflo_exposure import HALF, TURN, set_pose
from tests.test_coflo_exposure import room as resting_room
from tests.test_coflo_links import CFG, CUBE, FLIP, mesh_carrier, pose

DT = torch.float64
RHO = {0: (.6, .5, .4), 2: (.3, .3, .7)}                # the diffuse groups
LINKS = {k: v for k, v in CFG.items() if k != "keys"}


def diffuse(car, rho):
    """[3, n_out, n_in]: rho m 1^T, a diffuse response without the sampling error of a compiled one."""
    m = node_shares(car.nz, car.nphi, 11, car.device).view(car.nz, 1, -1).expand(-1, car.nphi, -1).reshape(-1)
    return (torch.tensor(rho, dtype=DT, device=car.device)[:, None, None] * m[None, :, None]).expand(-1, -1, car.NB * 49).float().contiguous()


def glossy(wi):
    """A lobe cos^40 around the mirror direction, weight .8; what falls below the surface is lost."""
    n = len(wi)
    u = torch.rand(n, 2, dtype=DT, device=wi.device)
    axis = wi * torch.tensor([-1., -1., 1.], dtype=wi.dtype, device=wi.device)
    side = torch.linalg.cross(axis, torch.tensor([[0., 1., 0.]], dtype=wi.dtype, device=wi.device).expand(n, 3))
    side = side / torch.linalg.norm(side, dim=-1, keepdim=True).clamp_min(1e-9)
    up = torch.linalg.cross(axis, side)
    c = u[:, 0] ** (1 / 41)
    s, ph = torch.sqrt(1 - c * c), 2 * math.pi * u[:, 1]
    wo = (s * torch.cos(ph))[:, None] * side + (s * torch.sin(ph))[:, None] * up + c[:, None] * axis
    return wo, torch.full((n, 3), .8, dtype=DT, device=wi.device), wo[:, 2] > 0


def materials(car):
    """A glossy floor (group 1); one more glossy piece on the ceiling and a diffuse one of another colour (group 2) beside it;
    everything else diffuse, with a texture."""
    floor, ceiling = (car.patch_surface == car.index[k] for k in ("floor", "ceiling"))

    def group_scale(patch, q):
        p = car.rays(patch, torch.zeros_like(patch), q)[0]
        corner = ceiling[patch] & (p[:, 1] > .6)
        group = torch.where(floor[patch] | (corner & (p[:, 0] > .6)), 1, torch.where(corner & (p[:, 0] < -.6), 2, 0))
        return group, (.7 + .2 * torch.sin(7 * p[:, :1])).expand(-1, 3).contiguous()
    return group_scale


def reading_points(car, n, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    draw = lambda *size: torch.rand(*size, generator=g, dtype=DT, device="cuda")
    return ((draw(n) * car.NP).long(), (draw(n) * car.NB).long(), draw(n, 4))


def spread_of(split, dense):
    """The rows of a dense incident state in a split one: (flux per node of the flat patches, values of the full ones, numbers of every part)."""
    car = split.carrier
    view = dense.values.view(car.NP, car.NB, 49, 49, 3)
    numbers = lambda part: part.op.encode(view[part.patches].transpose(2, 3).reshape(len(part), car.NB * 49, 49, 3))
    return view[split.flat_patches].sum((1, 3)), view[split.full_patches].reshape(-1, 3), [numbers(part) for part in split.parts]


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class SplitStatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        cls.car = car = SurfaceCarrier([
            spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
            spec("cube", "box", CUBE, .3), spec("ball", "sphere", pose(.3, (.5, .4, .9)), .3)], device="cuda")
        torch.manual_seed(0)
        lobe = AngularCompiler(car.nz, car.nphi, 7, 11).compile([glossy], 256, seed=1)
        cls.ops = rotation_operators({0: diffuse(car, RHO[0]), 1: lobe, 2: diffuse(car, RHO[2])}, car)
        cls.spatial = SpatialWeights(car, 7, 5, materials(car), per_node=64, seed=2, stratified=True)
        cls.exact = SplitResponse(car, cls.ops, cls.spatial, reduce=1e-9)       # leaves nothing out: the lobe as a mirror
        cls.short = SplitResponse(car, cls.ops, cls.spatial, reduce=.1)         # the lobe by its columns; that of 256 samples a node is noisy
        cls.adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        cls.coupling = scene_coupling(cls.adapter, car, ordered=True, **LINKS)

    def state(self, nodes, seed=1):
        """A dense state of random values."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = FunctionalField(self.car, *nodes)
        x.values = torch.rand(x.values.shape, generator=g, device="cuda") ** 3
        return x

    def split_state(self, response, dense):
        """A dense incident state on the patches of a split response."""
        out = response.incident()
        flat, full, held = spread_of(response.split, dense)
        out.flat[:] = flat
        if out.full is not None:
            out.full.values[:] = full
        for a, b in zip(out.held, held):
            a[:] = b
        return out

    def outgoing(self, split, seed=11):
        """An outgoing split state of random values."""
        out = SplitField(split, *OUTGOING)
        out.values[:] = torch.rand(out.values.shape, generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda") ** 3
        return out

    def close(self, state, dense, rtol):
        """An incident split state against a dense one."""
        flat, full, held = spread_of(state.split, dense)
        near = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=rtol * float(b.abs().max())) if b.numel() else None
        near(state.flat, flat)
        if state.full is not None:
            near(state.full.values, full)
        for a, b in zip(state.held, held):
            near(a, b)

    def test_the_patches_with_a_directed_group_hold_its_numbers(self):
        car, r = self.car, self.exact
        self.assertEqual(set(r.albedo), {0, 2})
        torch.testing.assert_close(r.albedo[0], torch.tensor(RHO[0], dtype=DT, device="cuda"), rtol=1e-5, atol=0)
        lobed = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        lobed[r.split.lobed_patches] = True
        floor, ceiling = (car.patch_surface == car.index[k] for k in ("floor", "ceiling"))
        self.assertTrue(bool(lobed[floor].all()))
        self.assertFalse(bool(lobed[~floor & ~ceiling].any()))
        held = self.spatial.groups[1][0]
        held = held[ceiling[held]]                                              # the glossy piece of the ceiling
        self.assertGreater(len(held), 0)
        self.assertTrue(bool(lobed[held].all()))
        self.assertLess(int(lobed[ceiling].sum()), int(ceiling.sum()))          # with its neighbours, not the whole face
        self.assertTrue(torch.equal(r.split.flat, ~lobed))
        self.assertEqual(len(r.split.full_patches), 0)                          # no boundary of a domain here
        lobe, flux = r.split.parts
        self.assertTrue(torch.equal(torch.sort(lobe.patches)[0], torch.nonzero(lobed)[:, 0]))
        self.assertTrue(torch.equal(torch.sort(flux.patches)[0], torch.nonzero(lobed & ceiling)[:, 0]))      # diffuse groups share these patches
        self.assertEqual(flux.op.numbers, 1)
        # nothing of the light on a state is lost by it
        x = self.state(INCIDENT)
        everywhere = torch.arange(car.NP, device="cuda")
        want = x.values.view(car.NP, car.NB, 49, 49, 3).sum((1, 3))
        torch.testing.assert_close(self.split_state(r, x).marginal(everywhere), want, rtol=1e-4, atol=0)
        with self.assertRaises(ValueError):                                     # columns do not tell the flux
            self.split_state(self.short, x).marginal(everywhere)
        some = torch.nonzero(~floor)[:, 0]
        torch.testing.assert_close(self.split_state(self.short, x).marginal(some), want[some], rtol=1e-4, atol=0)

    def test_rows_that_count_up_are_a_slice(self):
        self.assertEqual(run([4, 5, 6]), slice(4, 7))
        self.assertEqual(run([4, 6, 7]).tolist(), [4, 6, 7])
        self.assertEqual(run([]).tolist(), [])

    def test_packets_land_as_on_a_dense_state(self):
        car, r = self.car, self.exact
        g = torch.Generator(device="cuda").manual_seed(5)
        patch, bins, q = reading_points(car, 20000)
        flux = torch.rand((len(patch), 3), generator=g, device="cuda")
        for r in (self.exact, self.short):
            dense, split = FunctionalField(car, *INCIDENT), r.incident(moments=True)
            dense.add(patch, bins, q, flux)
            split.add(patch, bins, q, flux)
            self.close(split, dense, 1e-5)
        net = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        torch.testing.assert_close(split.moments.view(car.NP, car.NB, 5, 3), net.moments(dense.values, car.NP, car.NB), rtol=0, atol=1e-4)

    def test_light_gathered_by_direction_lands_as_packets_do(self):
        """SplitField.landing and take: the way of the kernels, against add()."""
        car = self.car
        patch, bins, q = reading_points(car, 20000)
        flux = torch.rand((len(patch), 3), device="cuda")
        for r in (self.exact, self.short):
            split, want = r.split, r.incident()
            keep = split.slots[patch] < 0
            want.add(patch[keep], bins[keep], q[keep], flux[keep])
            for skip in (None, split.lobed_patches[::3]):
                got = r.incident()
                light, plan = got.landing(skip)
                field = FunctionalField(car, *INCIDENT)
                field.add(patch[keep], bins[keep], q[keep], flux[keep])
                view = field.values.view(car.NP, car.NB, 49, 49, 3)[split.lobed_patches].transpose(2, 3).reshape(-1, car.NB * 49, 49, 3)
                self.assertEqual(plan.count, len(split.lobed_patches) - (0 if skip is None else len(skip)))
                light[plan.row[plan.row >= 0].long()] = view[plan.row >= 0]
                got.take((light, plan))
                for part, a, b in zip(split.parts, got.held, want.held):
                    b = b if skip is None else b * ~torch.isin(part.patches, skip)[:, None, None, None]
                    torch.testing.assert_close(a, b, rtol=0, atol=1e-5 * float(b.abs().max()))
            self.assertIsNone(r.incident().landing(split.lobed_patches))

    def test_light_at_most_direction_nodes_is_taken_by_dense_products_once_it_was_seen(self):
        """The product over the lit nodes alone is three to four times slower than the dense one where every node is lit: take() goes by the share of lit nodes that
        the take before of the same Landing found (the first one waits for its own), and gives the same numbers either way."""
        car, r = self.car, self.short
        split, nodes = r.split, car.NB * 49
        g = torch.Generator(device="cuda").manual_seed(9)
        draw = lambda *size: torch.rand(size, generator=g, device="cuda")
        self.assertTrue(all(isinstance(part.op, Columns) for part in split.parts))
        plan = r.incident().landing()[1]
        self.assertIs(r.incident().landing()[1], plan)                          # (kept by the split: what a take finds is there for the next)
        plan.lit = type(plan.lit)()
        sparse, calls = [], []
        way = Columns.add_lit
        for share in (1., .05, .05, 1., 1.):                                    # of the direction nodes that hold light
            got = r.incident()
            light, same = got.landing()
            self.assertIs(same, plan)
            light.copy_(draw(plan.count, nodes, 49, 3) * (draw(plan.count, nodes, 1, 1) < share))
            with mock.patch.object(Columns, "add_lit", autospec=True, side_effect=way) as lit:
                got.take((light, plan))
            sparse.append(lit.call_count > 0)
            calls.append(lit.call_count)
            for k, places, rows in plan.jobs:
                want = torch.zeros_like(got.held[k])
                want[places] = split.parts[k].op.encode(light[rows])
                torch.testing.assert_close(got.held[k], want, rtol=0, atol=1e-5 * float(want.abs().max()))        # (measured 2.6e-6 over the lit nodes, 0 by dense products)
        self.assertEqual(sparse, [False, False, True, True, False])            # all lit: dense at once; then every take as the light of the one before asks
        self.assertEqual(max(calls), len(plan.jobs))
        self.assertEqual(plan.lit.waited, 1)
        # where the Columns of a buffer are few (here the flux of four of twenty patches, beside a mirror's direction nodes), a look at its lit nodes costs more than their products
        r = self.exact
        got = r.incident()
        light, plan = got.landing()
        plan.lit = type(plan.lit)()
        light.copy_(draw(plan.count, nodes, 49, 3) * (draw(plan.count, nodes, 1, 1) < .05))
        with mock.patch.object(Columns, "add_lit", autospec=True, side_effect=way) as lit:
            got.take((light, plan))
        self.assertEqual((lit.call_count, plan.lit.waited, plan.lit.last), (0, 0, None))
        for k, places, rows in plan.jobs:
            want = r.split.parts[k].op.encode(light[rows])
            torch.testing.assert_close(got.held[k][places], want, rtol=0, atol=1e-5 * float(want.abs().max()))

    def test_responses_equal_those_on_dense_states(self):
        r, x = self.exact, self.state(INCIDENT)
        self.assertIsInstance(r.operators[1], Mirror)                           # every direction kept
        s = self.split_state(r, x)
        want = apply_response(x, self.ops, self.spatial).values
        out = r.respond(s)                                                      # a new state is written
        torch.testing.assert_close(out.dense().values, want, rtol=0, atol=2e-5 * float(want.abs().max()))        # (a diffuse patch sends the same in every direction)
        given = self.outgoing(r.split, 7)                                       # a given one is added to
        before = given.values.clone()
        r.respond(s, given)
        torch.testing.assert_close(given.values, before + out.values, rtol=0, atol=2e-5 * float(given.values.abs().max()))

    def test_small_patches_can_hold_the_flux_alone_and_answer_with_the_mean_albedo(self):
        """The economy that is off by default: on the patches named ``small`` a glossy group answers like a diffuse one of its mean albedo; elsewhere nothing changes."""
        car = self.car
        self.assertEqual(self.exact.plain, {})
        floor = car.patch_surface == car.index["floor"]
        small = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        small[torch.nonzero(floor)[::2, 0]] = True                              # every second patch of the glossy floor
        r = SplitResponse(car, self.ops, self.spatial, reduce=1e-9, small=small)
        rho = mean_albedo(self.ops[1])
        self.assertGreater(float(rho.min()), .5)                                # .8 less what the lobe loses below the surface
        self.assertLess(float(rho.max()), .8)
        torch.testing.assert_close(r.plain[1][0].cpu(), rho.cpu())
        self.assertTrue(torch.equal(r.plain[1][1], small))
        lobed = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        lobed[r.split.lobed_patches] = True
        self.assertTrue(bool(r.split.flat[small].all()))
        self.assertTrue(bool(lobed[floor & ~small].all()))
        # a response whose group 1 is diffuse with that albedo everywhere says what the small patches send; the response without the economy, what the others send
        even = SplitResponse(car, rotation_operators({0: diffuse(car, RHO[0]), 1: diffuse(car, tuple(rho.tolist())), 2: diffuse(car, RHO[2])}, car), self.spatial, reduce=1e-9)
        x = self.state(INCIDENT)
        rows = lambda field: field.dense().values.view(car.NP, -1, 3)
        got, plain, whole = (rows(k.respond(self.split_state(k, x))) for k in (r, even, self.exact))
        top = float(whole.abs().max())
        torch.testing.assert_close(got[small], plain[small], rtol=0, atol=2e-5 * top)
        torch.testing.assert_close(got[~small], whole[~small], rtol=0, atol=2e-5 * top)
        self.assertGreater(float((got[small] - whole[small]).abs().max()), .01 * top)          # (it is another response there)
        # and the read state
        patch, bins, q = reading_points(car, 20000)
        read = lambda k: k.readout().respond(self.split_state(k, x)).assemble().radiance(patch, bins, q)
        got, plain, whole = read(r), read(even), read(self.exact)
        on = small[patch]
        inner = on & (q[:, :2] > .26).all(1) & (q[:, :2] < .74).all(1)          # (between the inner nodes: those on a patch's edge are joined with a neighbour's, of another kind here)
        torch.testing.assert_close(got[inner], plain[inner], rtol=1e-3, atol=2e-5 * float(whole.max()))
        off = ~floor[patch]
        torch.testing.assert_close(got[off], whole[off], rtol=1e-3, atol=2e-5 * float(whole.max()))

    def test_the_smallest_patches_hold_no_more_than_their_share_of_the_area(self):
        car = self.car
        area = car.patch_area.double()
        for share in (0., .05, .3, 1.):
            small = smallest_patches(car, share)
            self.assertLessEqual(float(area[small].sum()), share * float(area.sum()) * (1 + 1e-12))
            if not bool(small.all()):                                           # the next one would be too much, and none of the others is smaller than one of these
                self.assertGreater(float(area[small].sum() + area[~small].min()), share * float(area.sum()))
                self.assertTrue(not bool(small.any()) or float(area[small].max()) <= float(area[~small].min()))

    def test_the_shorter_forms_of_a_response(self):
        """Every form sends as much light as the operator for even light; what it sends into other bins is what is said of it, by the operators written out; and that is the less, the more directions it has."""
        K = self.ops[1]
        whole, m = K.dense().to(DT), node_shares(4, 16, 7).view(4, 1, -1).expand(-1, 16, -1).reshape(-1)
        by_bin, forms, before = (lambda x: x.view(3, 64, 121, -1).sum(2)), shorter(K), (0, math.inf)
        self.assertGreater(len(forms), 4)
        self.assertEqual(forms[0][0].numbers, 1)
        self.assertIn(64, [op.numbers for op, _ in forms])                      # (the light by direction bins alone)
        for op, strayed in forms:
            some = op.dense().to(DT)
            wrong = .5 * ((by_bin(some) - by_bin(whole)).abs().sum(1) * m).sum(1) / (whole.sum(1) * m).sum(1)
            self.assertAlmostEqual(strayed, float(wrong.mean()), delta=1e-5)
            torch.testing.assert_close((some.sum(1) * m).sum(1), (whole.sum(1) * m).sum(1), rtol=1e-5, atol=0)
            self.assertTrue(op.numbers > before[0] and strayed < before[1] and op.frequency == sorted(op.frequency))
            before = op.numbers, strayed

    def test_a_patch_keeps_the_directions_that_are_worth_it(self):
        """worth(): the least of what strays and what is held, by the patch's own area: on a mesh patch by patch, whatever other patches there are; on an analytic surface the most that one of its patches asks for."""
        area = torch.tensor([.001, .1, 1., 4., .001, 1.], dtype=DT, device="cuda")
        car = SimpleNamespace(device="cuda", patch_area=area, patch_surface=torch.tensor([0, 0, 0, 0, 1, 1], device="cuda"), specs=[SimpleNamespace(patch_size=1., kind="mesh"), SimpleNamespace(patch_size=2., kind="rect")])
        strayed, numbers, price = [.5, .1, .02], [1, 64, 256], 1e-3
        pick = worth(car, torch.arange(6, device="cuda"), .8, strayed, numbers, price).tolist()
        cost = lambda a, k: a * .8 * strayed[k] + price * (numbers[k] + HOLDS * (k > 0))
        self.assertEqual(pick[:4], [min(range(3), key=lambda k: cost(a, k)) for a in area[:4].tolist()])
        self.assertEqual((pick[0], pick[3]), (0, 2))
        self.assertEqual(pick[4:], [pick[2]] * 2)
        car.patch_area = area * torch.tensor([1, 1, 1, 100., 1, 1], device="cuda")              # another patch grows: nothing changes for the others
        self.assertEqual(worth(car, torch.arange(6, device="cuda"), .8, strayed, numbers, price).tolist()[:3], pick[:3])
        self.assertEqual(worth(car, torch.arange(6, device="cuda"), .8, strayed, numbers, 0.).tolist(), [2] * 6)

    def test_a_response_in_shorter_forms(self):
        """SplitResponse(price=): with nothing to pay it is the whole response, at any price the flux alone, and in between the form that was chosen answers, in the state and for a reader."""
        car, x = self.car, self.state(INCIDENT)
        make = lambda price: SplitResponse(car, self.ops, self.spatial, reduce=1e-9, price=price)
        free, dear, some = make(0.), make(1e3), make(1e-4)
        self.assertEqual([op.numbers for _, op, _ in free.forms], [self.exact.operators[1].numbers])
        torch.testing.assert_close(free.respond(self.split_state(free, x)).values, self.exact.respond(self.split_state(self.exact, x)).values)
        self.assertEqual((dear.forms, bool(dear.split.flat.all())), ([], True))
        (_, op, on), = some.forms
        self.assertTrue(1 < op.numbers < free.forms[0][1].numbers and len(some.split.lobed_patches) == int(on.sum()))
        written = RotationOperator(op.dense().float().contiguous(), car.nz, car.nphi)
        glossy_patches = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        glossy_patches[self.spatial.groups[1][0]] = True
        want = apply_response(x, {0: self.ops[0], 1: written, 2: self.ops[2]}, self.spatial).values.view(car.NP, -1, 3)
        got = some.respond(self.split_state(some, x)).dense().values.view(car.NP, -1, 3)
        self.assertGreater(int((on & glossy_patches).sum()), 10)
        torch.testing.assert_close(got[on], want[on], rtol=0, atol=2e-5 * float(want.abs().max()))
        patch, bins, q = reading_points(car, 20000)
        read = lambda r: r.readout().respond(self.split_state(r, x)).assemble().radiance(patch, bins, q)
        near, far = (float((read(r) - read(self.exact))[on[patch]].abs().mean()) for r in (some, dear))
        self.assertLess(near, .6 * far)                                         # (nearer to the whole response than the flux alone)
        with self.assertRaisesRegex(ValueError, "one of them"):
            SplitResponse(car, self.ops, self.spatial, price=1e-4, small=on)

    def test_responses_that_hold_the_same_numbers_share_a_part(self):
        """Two glossy responses that both hold the light bin by bin: one part of the state, each patch answered by its own; the state, what it sends, its coupling and a reader's view are those of two parts."""
        car, K = self.car, self.ops[1]
        weaker = object.__new__(RotationOperator)
        weaker.nz, weaker.nphi, weaker.shape, weaker.spectrum = K.nz, K.nphi, K.shape, K.spectrum * torch.tensor([.9, .5, .3], device=K.spectrum.device).view(3, 1, 1, 1)
        ops = {0: self.ops[0], 1: K, 2: weaker}
        bins = lambda operator, **how: [f for f in shorter(operator, **how) if f[0].numbers in (1, 64)]
        with mock.patch.object(split_states, "shorter", bins), mock.patch.object(split_states, "lobe", lambda K, t: [op for op, _ in shorter(K) if op.numbers == 64][0]):
            one = SplitResponse(car, ops, self.spatial, price=0.)
            with mock.patch.object(split_states, "StateSplit", lambda c, flat, lobes: StateSplit(c, flat, [(op, p) for op, p in lobes if setattr(op, "shares", None) is None])):
                two = SplitResponse(car, ops, self.spatial, price=0.)
        mixed = [p for p in one.split.parts if len(p.ops) == 2]
        self.assertEqual((len(mixed), [len(p.ops) for p in two.split.parts][:2]), (1, [1, 1]))
        self.assertEqual(len(set(mixed[0].which.tolist())), 2)
        x = self.state(INCIDENT)
        a, b = (r.respond(self.split_state(r, x)) for r in (one, two))
        near = lambda u, v, rtol=3e-6: torch.testing.assert_close(u, v, rtol=0, atol=rtol * float(v.abs().max()))
        near(a.dense().values, b.dense().values)
        near(*(self.dense_flux(self.coupling.apply(s)) for s in (a, b)))
        patch, bins, q = reading_points(car, 20000)
        near(*(r.readout().respond(self.split_state(r, x)).assemble().radiance(patch, bins, q) for r in (one, two)))

    def dense_flux(self, incident):
        """[patches, s^2, 3]: the flux at the nodes of an incident split state, whatever parts it has: of a part that holds the light bin by bin the numbers of frequency 0, by what even light gives."""
        out = torch.zeros((self.car.NP, incident.nodes[0] ** 2, 3), device="cuda")
        out[incident.split.flat_patches] = incident.flat
        for part, z in zip(incident.split.parts, incident.held):
            m = part.op.E.sum(0) if part.op.numbers == 1 else torch.linalg.lstsq(part.op.E, torch.ones((len(part.op.E), 1), device="cuda")).solution[:, 0]
            out[part.patches] = torch.maximum(out[part.patches], torch.einsum("pnsc,n->psc", z, m if part.op.numbers > 1 else torch.ones(1, device="cuda")))
        return out

    def test_hidden_patches_are_left_out(self):
        car = self.car
        for r in (self.exact, self.short):
            x = self.state(INCIDENT)
            s = self.split_state(r, x)
            hidden = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            hidden[::2] = True
            with s.without(hidden):
                got = r.respond(s)
            self.assertIsNone(s.hidden)
            self.assertTrue(torch.equal(got.dark, hidden))                      # known to hold nothing there: the coupling leaves them out
            x.values.view(car.NP, -1, 3)[hidden] = 0
            want = r.respond(self.split_state(r, x))
            self.assertIsNone(want.dark)
            torch.testing.assert_close(got.values, want.values, rtol=0, atol=1e-6 * float(want.values.abs().max()))
            a, b = self.coupling.apply(got), self.coupling.apply(want)
            torch.testing.assert_close(a.values, b.values, rtol=0, atol=2e-5 * float(b.values.abs().max()))
            self.assertIsNone(r.respond(self.split_state(r, x), got).dark)      # with more light in it that is not so any more

    def test_a_state_hidden_on_every_lobed_patch_is_coupled_like_the_dense_one(self):
        """What the first response of a composition gives where every lobed patch is a chain surface (compose: they are hidden for it): no lobed patch sends,
        and the coupling has no operator to read."""
        car, C = self.car, self.coupling
        for r in (self.exact, self.short):
            split = r.split
            hidden = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            hidden[split.lobed_patches] = True
            s = self.split_state(r, self.state(INCIDENT))
            with s.without(hidden):
                out = r.respond(s)
            self.assertTrue(bool(out.dark[split.lobed_patches].all()))
            want = C.apply(out.dense())
            self.assertGreater(float(want.values.abs().max()), 0.)
            got = C.apply(out)
            self.close(got, want, 2e-5)                                         # (measured 9.1e-7)
            unread = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            unread[split.flat_patches[::3]] = unread[split.lobed_patches[::2]] = True
            given = SplitField(split, *INCIDENT)
            given.values.fill_(.5)
            C.apply(out, given, unread=unread, over=True)                       # in place of what is there, with patches that nobody reads
            want.values.view(car.NP, -1, 3)[unread] = 0
            self.close(given, want, 2e-5)                                       # (1.2e-6)
            out.dark = None                                                     # the same state, not known to be dark: the lobed patches send their zeros
            torch.testing.assert_close(C.apply(out).values, got.values, rtol=0, atol=3e-6 * float(got.values.abs().max()))        # (2.9e-7)

    def test_a_lobe_by_its_columns_is_within_the_tolerance(self):
        x = self.state(INCIDENT)
        self.assertIsInstance(self.short.operators[1], Columns)
        self.assertLess(self.short.operators[1].numbers, 392)
        got, want = (r.respond(self.split_state(r, x)).dense().values for r in (self.short, self.exact))
        self.assertLess(float((got - want).norm() / want.norm()), .1)
        self.assertLess(sum(self.short.split.sizes(*INCIDENT)), .3 * sum(self.exact.split.sizes(*INCIDENT)))

    def test_the_global_state_equals_the_dense_one(self):
        car = self.car
        torch.manual_seed(3)
        dense = self.coupling.source()
        sources = [(r, self.coupling.source(r.incident(moments=True))) for r in (self.exact, self.short)]
        for _, split in sources:
            self.close(split, dense, 1e-5)
        features = torch.rand((car.NP, 16), device="cuda")
        F, _ = self.coupling.form_factors()
        geometry = self.coupling.patch_geometry(features, ((0., 0., 1.), 1.))
        torch.testing.assert_close(geometry.F, F.to(geometry.F.dtype))
        for net, geo in ((PersistentGenerator(token=32, rounds=2, K=4), (LocalGeometry(car, features), self.coupling.rel)),
                         (GlobalGenerator(), geometry)):
            net = net.to("cuda").eval()
            want = global_incident(net, geo, dense)
            self.assertGreater(float(want.values.abs().sum()), 0.)
            for r, split in sources:
                self.close(r.global_incident(net, geo, split), want, 1e-4)
            net.zero_patches = car.patch_surface == car.index["ball"]           # patches on which E is taken as zero
            E = r.global_incident(net, geo, split)
            self.assertEqual(float(E.marginal(torch.nonzero(net.zero_patches)[:, 0]).abs().max()), 0.)
            self.assertGreater(float(E.values.abs().sum()), 0.)

    def test_the_coupling_kernel_equals_the_tensor_path(self):
        def check(C, split, rtol=2e-5):
            car, out = C.car, self.outgoing(split)
            want = C.apply(out.dense())
            got = C.apply(out)
            self.close(got, want, rtol)
            unread = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            for kind in (split.full_patches[::2], split.flat_patches[::3], split.lobed_patches[::2]):
                unread[kind] = True
            some = C.apply(out, unread=unread)
            want.values.view(car.NP, -1, 3)[unread] = 0
            self.close(some, want, rtol)
            given = SplitField(split, *INCIDENT)
            given.values.fill_(.5)
            C.apply(out, given)                                                 # added to what is there ..
            torch.testing.assert_close(given.values, got.values + .5, rtol=1e-5, atol=1e-5 * float(got.values.max()))
            C.apply(out, given, over=True)                                      # .. or in its place
            torch.testing.assert_close(given.values, got.values, rtol=0, atol=1e-5 * float(got.values.max()))
        check(self.coupling, self.short.split)
        check(self.coupling, self.exact.split, 1e-4)                            # sums over thousands of nodes
        # a covered part (an object at rest on the floor), and a mesh with weighted charts
        car = resting_room(0.)
        cover = Exposure(car)
        self.assertGreater(len(cover.partial), 0)
        relation = KernelLinkRelation(car, angles=True, ordered=False, exposure=cover, **CFG)
        for kinds in (("ceiling",), ("floor", "cube"), ()):                     # which surfaces keep the direction
            check(LinkCoupling(relation, exposure=cover), self.split_of(car, kinds))
        check(LinkCoupling(relation, exposure=cover), self.split_of(car, ("cube",), ("floor", "ceiling")), 1e-4)
        car = mesh_carrier()
        for kinds in (("ball",), ("floor",)):
            check(LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG)), self.split_of(car, kinds))
        check(LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG)), self.split_of(car, (), ("ball", "floor")), 1e-4)

    def test_light_that_is_looked_at_lies_on_curved_receivers_as_the_links_say(self):
        """C with ``seen``, for a relation that keeps the fans of its links: the kernel against the tensor path; on lobed patches the light of all directions together."""
        car = mesh_carrier()
        C, plain = (LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, fans=fans, **CFG)) for fans in (True, False))
        ball = car.patch_surface == car.index["ball"]
        flux = lambda dense: dense.values.view(car.NP, car.NB, 49, 49, 3).sum((1, 3))
        for split in (self.split_of(car, ()), self.split_of(car, ("floor",)), self.split_of(car, (), ("ball", "floor"))):
            out = self.outgoing(split)
            even, want, got = C.apply(out), C.apply(out.dense(), seen=True), C.apply(out, seen=True)
            for state in (plain.apply(out, seen=True), plain.apply(out)):        # .. without fans it is what it was
                torch.testing.assert_close(state.values, even.values, rtol=0, atol=2e-5 * float(even.values.max()))
            near = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=2e-5 * float(b.max()))
            want, before = flux(want), flux(C.apply(out.dense()))
            near(got.flat, want[split.flat_patches])
            if got.full is not None:
                near(got.full.values.view(len(split.full_patches), car.NB, 49, 49, 3).sum((1, 3)), want[split.full_patches])
            for part, z in zip(split.parts, got.held):
                if isinstance(part.op, Mirror) or part.op.numbers == 1:         # (the others do not hold the flux)
                    near(z.sum(1), want[part.patches])
            torch.testing.assert_close(want[~ball], before[~ball], rtol=0, atol=2e-5 * float(before.max()))
            self.assertGreater(float((want[ball] - before[ball]).norm() / before[ball].norm()), .05)
            total = lambda x: x[ball].sum((0, 1))                               # as much light, but for what the uneven cells of a chart weigh
            torch.testing.assert_close(total(want), total(before), rtol=.03, atol=0)

    def test_a_patch_without_light_is_known_to_send_none(self):
        """``unlit``: what a state says of the light that it does not have; the coupling then passes over the entries that leave these patches."""
        r = self.short
        for lobed in (False, True):
            incident = self.split_state(r, self.state(INCIDENT, 5))
            incident.unlit = torch.zeros(self.car.NP, dtype=torch.bool, device="cuda")
            incident.unlit[r.split.lobed_patches[::2] if lobed else r.split.flat_patches[::3]] = True
            if lobed:
                for part, z in zip(r.split.parts, incident.held):
                    z[incident.unlit[part.patches]] = 0
            else:
                incident.flat[incident.unlit[r.split.flat_patches]] = 0
            out = r.respond(incident)
            self.assertTrue(torch.equal(out.unlit, incident.unlit))
            self.assertEqual(float(out.flat[out.unlit[r.split.flat_patches]].abs().sum() + sum(z[out.unlit[p.patches]].abs().sum() for p, z in zip(r.split.parts, out.held))), 0.)
            got = self.coupling.apply(out).values.clone()
            out.unlit = None
            torch.testing.assert_close(got, self.coupling.apply(out).values, rtol=1e-5, atol=1e-6 * float(got.max()))
            r.respond(incident, out)                                            # on top of what is there: nothing is known of it
            self.assertIsNone(out.unlit)
        # a black surface sends nothing, whatever arrives
        dark = SplitResponse(self.car, rotation_operators({0: diffuse(self.car, (0., 0., 0.)), 1: self.ops[1], 2: diffuse(self.car, RHO[2])}, self.car), self.spatial, reduce=.1)
        out = dark.respond(self.split_state(dark, self.state(INCIDENT, 5)))
        self.assertGreater(int(out.unlit.sum()), 0)
        self.assertEqual(float(out.flat[out.unlit[dark.split.flat_patches]].abs().sum()), 0.)
        self.assertTrue(torch.equal(dark.respond(self.split_state(dark, self.state(INCIDENT, 6)), out).unlit, out.unlit))

    def test_entries_listed_by_their_sender_give_what_they_give_where_they_lie(self):
        """The entries that read the numbers of a lobed sender are done sender after sender, by lanes of their own."""
        car = mesh_carrier()
        C = LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG))
        out = self.outgoing(self.split_of(car, (), ("ball", "floor")))
        got = C.apply(out)
        kernel = C._kernel
        order, listed, *_ = kernel._ordered(C.rel, entry_rows(C.rel))
        listed = int(listed)
        self.assertTrue(0 < listed < len(order))
        self.assertEqual(len(torch.unique(order[:listed])), listed)
        kernel._ordered = lambda rel, rows: (None,) * 4                         # every entry where it lies
        plain = C.apply(out)
        del kernel._ordered
        torch.testing.assert_close(got.values, plain.values, rtol=0, atol=2e-6 * float(plain.values.max()))     # the same sums in another order (measured 3e-7)

    def test_what_a_cover_needs_follows_an_object_that_moves(self):
        """The places of the entries are kept from one pose to the next while no patch has a covered part for the first time, and the matrices of the covered parts are
        written for the patches that have one now: at every pose the kernel gives what the tensor path gives there."""
        car = resting_room(0.)
        cover = Exposure(car)
        C = LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, exposure=cover, **CFG), exposure=cover)
        splits = [self.split_of(car, ("cube",), ("floor", "ceiling")), self.split_of(car, ("floor",)), self.split_of(car, ())]
        unread = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        unread[::5] = True
        for split, rtol in zip(splits, (1e-4, 2e-5, 2e-5)):
            out, kernel, layouts, exposed = self.outgoing(split), None, [], 0
            for lift, shift in ((0., (-.2, .1)), (0., (-.15, .12)), (0., (.3, -.3)), (.5, (.3, -.3)), (0., (-.2, .1)), (0., (.3, -.3))):
                set_pose(car, "cube", pose(HALF, (*shift, HALF + lift), TURN))
                C.update()
                want = C.apply(out.dense())
                self.close(C.apply(out), want, rtol)
                want.values.view(car.NP, -1, 3)[unread] = 0
                self.close(C.apply(out, unread=unread), want, rtol)
                kernel = kernel or C._kernel
                self.assertIs(C._kernel, kernel)
                layouts.append(kernel.layouts)
                exposed += sum(int((kept["read"]["reads"] == 2).sum()) for kept in kernel._left.values())
            self.assertEqual(layouts[-1], layouts[2])                           # lifted off the floor, and back where it has been: the places stay
            if len(split.flat_patches) < car.NP:                                # onto patches that had no covered part: where they keep the direction they get the finer cells
                self.assertGreater(layouts[2], layouts[0])
            if split.parts:                                                     # mirrors with a covered part were among the senders: read as the exposed part of their nodes
                self.assertGreater(exposed, 0)

    def split_of(self, car, directed, lobed=()):
        """directed: surfaces of full patches; lobed: the first by the columns of the glossy lobe, and as a mirror on some of its patches; the second as a mirror, with
        another mirror or a diffuse part beside it."""
        on = lambda name: car.patch_surface == car.index[name]
        flat, parts = torch.ones(car.NP, dtype=torch.bool, device=car.device), []
        for name in (*directed, *lobed):
            flat[on(name)] = False
        if lobed:
            columns, mirror = self.short.operators[1], self.exact.operators[1]
            first, second = (torch.nonzero(on(name))[:, 0] for name in lobed)
            parts = [(columns, first), (mirror, torch.cat((first[::3], second))), (mirror, second[1::2]), (Columns.uniform(car.nz, car.nphi, 11, 7), second[::2])]
        return StateSplit(car, flat, parts)

    def test_a_coupling_without_entries_leaves_the_state_or_clears_it(self):
        alone = SurfaceCarrier(self.car.specs[:1], device="cuda")               # one flat surface sees nothing
        C = LinkCoupling(KernelLinkRelation(alone, angles=True, ordered=False, **CFG))
        self.assertEqual(len(C.rel.row), 0)
        split = self.split_of(alone, ("floor",))
        given = SplitField(split, *INCIDENT)
        given.values.fill_(2.)
        out = SplitField(split, *OUTGOING)
        C.apply(out, given)
        self.assertEqual(float(given.values.min()), 2.)
        C.apply(out, given, over=True)
        self.assertEqual(float(given.values.abs().max()), 0.)

    def test_the_read_state_equals_the_dense_one(self):
        car, r = self.car, self.exact
        x = self.state(INCIDENT)
        s = self.split_state(r, x)
        patch, bins, q = reading_points(car, 40000)
        for poles in (False, True):
            dense = MaterialReadout(car, self.spatial).respond(x, self.ops).assemble(poles=poles)
            split = r.readout().respond(s).assemble(poles=poles)
            want, got = dense.radiance(patch, bins, q), split.radiance(patch, bins, q)
            torch.testing.assert_close(got, want, rtol=1e-3, atol=2e-5 * float(want.max()))
        self.assertLess(split.nbytes(), .6 * dense.nbytes())
        # a covered part acts on the numbers of a lobe as on the nodes that they send, and the nodes are there without an assembly
        cover = SimpleNamespace(normalise=lambda v, s_in, s_out, patches=None, keep=None: v.mul_(1 + torch.arange(25, device="cuda").view(-1, 1, 1) / 25) if len(v) else v)
        for short in (r, self.short):
            state, late = short.readout().respond(self.split_state(short, x)).expose(cover), short.readout().respond(self.split_state(short, x))
            self.assertIsNotNone(late.numbers)
            late.values                                                         # (they are written)
            self.assertIsNone(late.numbers)
            a, b = (f.assemble().radiance(patch, bins, q) for f in (state, late.expose(cover)))
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5 * float(b.max()))
        # without the rows of a surface that the reader never reads
        floor = car.patch_surface == car.index["floor"]
        part = r.readout(floor).respond(s).assemble(poles=True)
        k = ~floor[patch]
        torch.testing.assert_close(part.radiance(patch[k], bins[k], q[k]), got[k], rtol=0, atol=1e-6 * float(want.max()))
        self.assertLess(part.nbytes(), split.nbytes())
        with self.assertRaises(ValueError):
            part.radiance(patch, bins, q)

    def test_the_composition_equals_the_dense_one(self):
        car = self.car
        torch.manual_seed(3)
        net = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        geometry = (LocalGeometry(car, torch.rand((car.NP, 16), device="cuda")), self.coupling.rel)
        common = dict(launches=1, packets=1, seed=5, coupling=self.coupling)
        patch, bins, q = reading_points(car, 40000, 9)
        for total, kw in ((coflo_total, dict(generator=net, geometry=geometry)), (coflo_total, dict(generator=None, geometry=None)),
                          (explicit_total, dict(orders=4))):
            read = MaterialReadout(car, self.spatial)
            dense, _ = total(self.adapter, car, self.ops, self.spatial, read=read, **common, **kw)
            split, _ = total(self.adapter, car, None, None, read=self.exact.readout(), states=self.exact, **common, **kw)
            want, got = (f.assemble().radiance(patch, bins, q) for f in (dense, split))
            self.assertGreater(float(want.mean()), 0.)
            torch.testing.assert_close(got, want, rtol=1e-3, atol=2e-5 * float(want.max()))
        with self.assertRaises(ValueError):                                     # the read response of another object
            coflo_total(self.adapter, car, None, None, read=read, states=self.exact, generator=None, geometry=None, **common)


if __name__ == "__main__":
    unittest.main()
