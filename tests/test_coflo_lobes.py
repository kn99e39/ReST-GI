"""The numbers that a response tells apart of its light (coflo.transport.lobes): both forms of an operator against the dense product."""
import math
import unittest
from types import SimpleNamespace

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.transport import lobes
from coflo.transport.lobes import Columns, LitShare, Mirror, Nodes, Senders, Weigh, lit_nodes, lit_step, lobe, node_shares, sector_waves
from coflo.transport.operator import AngularCompiler, RotationOperator
from coflo.transport.readout import join_directions

NZ, NPHI, NB, AI, AO = 4, 16, 64, 7, 11
TINT = torch.tensor([.9, .6, .3])


def reflect(power, tint=None):
    """A lobe cos^power around the mirror direction; what falls below the surface is lost."""
    def sample(wi):
        n, d = len(wi), dict(dtype=wi.dtype, device=wi.device)
        u = torch.rand(n, 2, **d)
        axis = wi * torch.tensor([-1., -1., 1.], **d)
        side = torch.linalg.cross(axis, torch.tensor([[0., 1., 0.]], **d).expand(n, 3))
        side = side / torch.linalg.norm(side, dim=-1, keepdim=True).clamp_min(1e-9)
        up = torch.linalg.cross(axis, side)
        c = u[:, 0] ** (1 / (power + 1))
        s, ph = torch.sqrt(1 - c * c), 2 * math.pi * u[:, 1]
        wo = (s * torch.cos(ph))[:, None] * side + (s * torch.sin(ph))[:, None] * up + c[:, None] * axis
        weight = torch.full((n, 3), .8, **d)
        if tint is not None:                                                    # a colour that changes with the angle
            weight = weight * (tint.to(**d) + (1 - tint.to(**d)) * (1 - wi[:, 2:]) ** 2)
        return wo, weight, wo[:, 2] > 0
    return sample


def coated(wi):
    """A narrow lobe over a diffuse base."""
    (a, wa, ok), n = reflect(4000)(wi), len(wi)
    u = torch.rand(n, 3, dtype=wi.dtype, device=wi.device)
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    b, on = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1), u[:, 2] < .5
    return torch.where(on[:, None], a, b), wa, torch.where(on, ok, torch.ones_like(ok))


def off(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class LobesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        make = lambda f: RotationOperator(AngularCompiler(NZ, NPHI, AI, AO).compile([f], 1024, seed=1), NZ, NPHI)
        cls.glossy, cls.mirror, cls.tinted, cls.coat = make(reflect(12)), make(reflect(4000)), make(reflect(4000, TINT)), make(coated)
        g = torch.Generator(device="cuda").manual_seed(4)
        cls.draw = staticmethod(lambda *size: torch.rand(size, generator=g, device="cuda"))
        cls.columns, cls.near, cls.near_tinted = lobe(cls.glossy, .02), lobe(cls.mirror, .02), lobe(cls.tinted, .02)

    def numbers(self, op, patches=3, rows=25):
        """The numbers of a random incident state, and what the dense operator makes of the state: [patches, NB, rows, A^2, 3]."""
        x = self.draw(patches, NB * AI * AI, rows, 3) ** 3
        want = torch.einsum("coi,pirc->proc", op.dense().to(torch.float32), x).view(patches, rows, NB, AO * AO, 3).transpose(1, 2)
        return op.encode(x), want

    def test_the_form_follows_the_lobe(self):
        self.assertIsInstance(self.columns, Columns)
        self.assertLess(self.columns.numbers, 200)
        for op in (self.near, self.near_tinted):
            self.assertIsInstance(op, Mirror)
            self.assertEqual(op.numbers, NB * AI * AI)

    def test_columns_leave_out_what_is_below_the_tolerance(self):
        for tolerance in (.02, .1):
            op = Columns(self.glossy, tolerance)
            m_out, m_in = (node_shares(NZ, NPHI, a) for a in (AO, AI))              # of one sector
            K = self.glossy.dense()
            rho = float((K.double().sum(1) @ m_in.view(NZ, 1, -1).expand(-1, NPHI, -1).reshape(-1)).max())
            B = RotationOperator((op.dense() - K).float(), NZ, NPHI).spectrum.to(torch.complex128) * m_in.sqrt() / m_out.sqrt()[:, None]      # what is left out, by azimuth frequency
            error = torch.linalg.eigvalsh(B.mH @ B).amax((1, 2)).sqrt()                                  # its largest singular value for each colour
            self.assertLess(float(error.max()), tolerance * math.sqrt(3) * rho)     # one basis for the three channels
            self.assertGreater(float(error.max()), .1 * tolerance * rho)
        self.assertLess(op.numbers, self.columns.numbers)

    def test_the_direction_nodes_of_both_forms_equal_the_dense_product(self):
        for op in (self.columns, self.near, self.near_tinted):
            z, want = self.numbers(op)
            given = self.draw(*want.shape)
            self.assertLess(off(op.table(z, given.clone()), want), 2e-6)
            self.assertLess(off(op.table(z, given.clone(), add=True), given + want), 2e-6)
            if isinstance(op, Columns):
                measure = math.pi * node_shares(NZ, NPHI, AO).view(NZ, 1, 1, AO * AO, 1).expand(-1, NPHI, -1, -1, -1).reshape(NB, 1, AO * AO, 1)
                self.assertLess(off(op.table(z, given.clone(), radiance=True) * measure, want), 2e-6)

    def test_the_readout_s_joins_are_part_of_the_joined_operator(self):
        for op in (self.columns, self.near):
            z, want = self.numbers(op)
            want = want.reshape(3, NZ, NPHI, 25, AO, AO, 3).double()
            join_directions(want)
            self.assertLess(off(op.joined().table(z, torch.empty((3, NB, 25, AO * AO, 3), device="cuda")), want.view(3, NB, 25, AO * AO, 3)), 3e-6)

    def test_numbers_from_modes_equal_those_of_the_state(self):
        modes, coefficients = self.draw(6, 49, AI * AI), self.draw(3, NB, 3, 6)
        state = torch.einsum("pbcr,rsa->pbasc", coefficients, modes).reshape(3, NB * AI * AI, 49, 3)
        for op in (self.columns, self.near, Columns.uniform(NZ, NPHI, AO, AI)):
            self.assertLess(off(op.from_modes(coefficients, op.onto(modes)), op.encode(state)), 2e-6)

    def test_numbers_from_modes_are_written_where_the_state_lies(self):
        modes, coefficients = self.draw(6, 49, AI * AI), self.draw(5, NB, 3, 6)
        state = torch.einsum("pbcr,rsa->pbasc", coefficients, modes).reshape(5, NB * AI * AI, 49, 3)
        for op in (self.columns, self.near, Nodes(NZ, NPHI, incident=AI, outgoing=AO)):
            table, want = op.onto(modes), op.encode(state)
            for kind in (torch.float32, torch.float64):
                out = torch.full(want.shape, 7., dtype=kind, device="cuda")
                self.assertIs(op.from_modes(coefficients, table, out=out), out)
                self.assertLess(off(out, want), 2e-6)                               # (measured 5e-7)
            self.assertLess(off(op.from_modes(coefficients[1:3], table), want[1:3]), 2e-6)

    def test_columns_of_a_turning_operator_are_waves_in_azimuth_and_light_by_its_waves_gives_their_numbers(self):
        """The light sector after sector, ring within sector, as a coupling lets it land: the product with the waves of the sectors, then one with the columns of every
        frequency, in place of the product with all direction nodes. Against that product in double precision: in single precision it is itself off by 1.2e-6 and
        2.3e-6 on the first two of these operators."""
        nodes, cells, waves = AI * AI, 5, sector_waves(NPHI)
        for op in (self.columns, Columns(self.tinted, .3), Columns.uniform(NZ, NPHI, AO, AI)):
            M, row = op.waves
            self.assertEqual((len(M), M.shape[2], len(row)), (NPHI // 2 + 1, 2 * NZ * nodes, op.numbers))
            light = self.draw(NPHI, NZ, nodes, 6, cells * 3)                                         # [sector, ring, node, patch, values]
            by_bin = light.permute(3, 1, 0, 2, 4).reshape(6, NB * nodes, cells, 3)
            want = torch.einsum("ir,pivc->prvc", op.E.double(), by_bin.double())
            got = op.from_waves((waves @ light.view(NPHI, -1)).view(len(M), -1, 6, cells * 3))
            self.assertLess(off(got.view(6, op.numbers, cells, 3), want), 1e-6)                     # (measured 3.1e-7)
            some = torch.tensor([4, 1], device="cuda")
            got = op.from_waves((waves @ light.view(NPHI, -1)).view(len(M), -1, 6, cells * 3), some)
            self.assertLess(off(got.view(2, op.numbers, cells, 3), want[some]), 1e-6)

    def test_columns_that_are_no_waves_say_so(self):
        op = Columns.uniform(NZ, NPHI, AO, AI)
        other = object.__new__(Columns)
        other._set(NZ, NPHI, self.draw(NB * AI * AI, 3), op._sent.expand(-1, -1, 3), [0, 1, 1], [0, 1, -1], op.m_out)
        self.assertIsNone(other.waves)
        modes, coefficients = self.draw(6, 49, AI * AI), self.draw(2, NB, 3, 6)
        state = torch.einsum("pbcr,rsa->pbasc", coefficients, modes).reshape(2, NB * AI * AI, 49, 3)
        self.assertLess(off(other.from_modes(coefficients, other.onto(modes)), other.encode(state)), 2e-6)

    def test_light_is_added_to_numbers_that_are_there(self):
        x = self.draw(3, NB * AI * AI, 49, 3)
        for op in (self.columns, self.near):
            z = self.draw(3, op.numbers, 49, 3)
            want = z + op.encode(x)
            op.add(x, z)
            self.assertLess(off(z, want), 1e-6)

    def test_light_that_fills_few_direction_nodes_is_added_from_those_alone(self):
        op, flux = self.columns, Columns.uniform(NZ, NPHI, AO, AI)
        x = torch.zeros((6, NB * AI * AI, 49, 3), device="cuda")
        for row, share in ((0, .02), (1, .3), (3, 1.), (4, .001), (5, .05)):                        # (a patch that got nothing; one that is lit throughout)
            on = torch.nonzero(self.draw(NB * AI * AI) < share)[:, 0]
            x[row, on] = torch.where(self.draw(len(on), 49, 3) < .2, self.draw(len(on), 49, 3), 0.)   # (and few places of a lit node)
        x[5, 77, 48, 2] = 3.                                                    # (one value in the last places of a node)
        place, order = lit = lit_nodes(op.run, x)
        want = (x != 0).flatten(2).any(2)
        torch.testing.assert_close(place[:, -1].long(), want.sum(1))
        for row in range(len(x)):
            self.assertEqual(order.view(len(x), -1)[row, :int(want[row].sum())].tolist(), torch.nonzero(want[row])[:, 0].tolist())
        for some, rows, places in ((op, slice(0, 6), slice(1, 7)), (op, torch.tensor([4, 1, 5], device="cuda"), torch.tensor([0, 6, 2], device="cuda")),
                                   (op, slice(2, 5), torch.tensor([5, 0, 3], device="cuda")), (flux, slice(0, 6), slice(1, 7))):
            z = self.draw(8, some.numbers, 49, 3)
            want = z.clone()
            want[places] += some.encode(x[rows])
            some.add_lit(x, lit, rows, z, places)
            self.assertLess(off(z, want), 1e-6)                                 # 0: the sum goes over the nodes in the order of the dense product's

    def test_a_launch_of_the_lit_node_product_is_bounded_by_what_its_lanes_multiply(self):
        """A lane fills the numbers up to whole tiles of 32, so that is what the bound of a launch has to count; and the launches of one call give what one launch gives."""
        nodes = NB * AI * AI
        for numbers in (1, 13, 32, 33, 40, 64, 65, 95, 300):
            for values in (75, 147):
                step, patch = lit_step(numbers, values, nodes), -(-numbers // 32) * 32 * values * nodes      # (what the lanes of one patch multiply where every node is lit)
                self.assertGreater(step, 1)
                self.assertLessEqual(step * patch, lobes.LIT_PRODUCTS)
                self.assertGreater((step + 1) * patch, lobes.LIT_PRODUCTS)
        self.assertEqual(lit_step(3200, 147, 1 << 20), 1)                       # (a patch is not split)
        op, flux = self.columns, Columns.uniform(NZ, NPHI, AO, AI)
        x = self.draw(7, nodes, 49, 3) * (self.draw(7, nodes, 1, 1) < .1)
        lit, bound = lit_nodes(op.run, x), lobes.LIT_PRODUCTS
        try:
            index = lambda *rows: torch.tensor(rows, device="cuda")
            for some, rows, places in ((op, slice(0, 7), slice(1, 8)), (op, index(4, 1, 5, 0, 6), index(0, 6, 2, 7, 3)), (flux, slice(0, 7), slice(1, 8))):
                got = []
                for patches in (7, 2, 1):                                       # patches a launch
                    lobes.LIT_PRODUCTS = patches * -(-some.numbers // 32) * 32 * 147 * nodes
                    self.assertEqual(lit_step(some.numbers, 147, nodes), patches)
                    z = torch.zeros((8, some.numbers, 49, 3), device="cuda")
                    some.add_lit(x, lit, rows, z, places)
                    got.append(z)
                want = torch.zeros_like(got[0])
                want[places] += some.encode(x[rows])
                self.assertLess(off(got[0], want), 1e-6)                        # (0 with the 56 numbers; 4e-7 with the one, which the dense product adds up in another order)
                self.assertTrue(torch.equal(got[0], got[1]) and torch.equal(got[0], got[2]))
        finally:
            lobes.LIT_PRODUCTS = bound

    def test_the_share_of_lit_nodes_is_that_of_the_look_before_and_only_the_first_look_waits(self):
        nodes, share = NB * AI * AI, LitShare()
        self.assertIsNone(share.last)
        seen = []
        for lit in (.5, .02, 1., 0., .1):
            x = self.draw(3, nodes, 49, 3) * (self.draw(3, nodes, 1, 1) < lit)
            place, order = lit_nodes(self.columns.run, x, lambda place: seen.append((share(place), int((x != 0).flatten(2).any(2).sum()) / (3 * nodes))) or seen[-1][0] <= .25)
            self.assertEqual(order is None, seen[-1][0] > .25)
        went_by, was = zip(*seen)
        self.assertEqual(went_by[0], was[0])                                    # the first look waits for its own count ..
        self.assertEqual(went_by[1:], was[:-1])                                 # .. every later one goes by the look before
        self.assertEqual(share.waited, 1)

    def test_the_uniform_column_is_the_diffuse_response(self):
        op = Columns.uniform(NZ, NPHI, AO, AI)
        z, want = self.numbers(op)
        self.assertEqual(op.numbers, 1)
        self.assertLess(off(op.table(z, torch.empty_like(want).contiguous()), want), 1e-6)
        torch.testing.assert_close(want.sum((1, 3)), z[:, 0], rtol=1e-5, atol=0)                    # it keeps the flux

    def test_weigh_is_a_matrix_on_the_nodes(self):
        for shape in ((3, 30, 25), (3, 3, 25, 49)):
            W, x, y = self.draw(*shape), self.draw(5, 6, shape[-1], 3), self.draw(7, 6, shape[-2], 3)
            product = lambda k, a: torch.einsum("crk,ikc->irc" if W.dim() == 4 else "rk,ikc->irc", W[k], x[a])
            index = lambda v: torch.tensor(v, device="cuda")
            for of, to in (([3, 0, 2], [6, 1, 0]), ([1, 2, 3], [4, 5, 6])):
                want = y.clone()
                for k, (a, b) in enumerate(zip(of, to)):
                    want[b] = product(k, a)
                rows = [index(of), index(to)] if of[0] == 3 else [slice(1, 4), slice(4, 7)]
                weigh = Weigh(W, *rows)
                torch.testing.assert_close(weigh(x, y.clone()), want, rtol=1e-5, atol=1e-5)
                both = weigh(x, y.clone(), add=True)
                torch.testing.assert_close(both[to], y[to] + want[to], rtol=1e-5, atol=1e-5)
            part = Weigh(W).some(slice(1, 3))(x[3:].contiguous(), torch.empty((2, 6, shape[-2], 3), device="cuda"))
            torch.testing.assert_close(part, torch.stack([product(1, 3), product(2, 4)]), rtol=1e-5, atol=1e-5)

    def test_weigh_takes_other_matrices_for_some_jobs_and_gives_the_own_ones_back(self):
        """What the covered parts of patches need: after an edit the matrices of those patches are written, and the ones of the edit before are the surface's own again."""
        import numpy as np
        W, x = self.draw(5, 30, 25), self.draw(5, 6, 25, 3)
        given, weigh, run = W.clone(), Weigh(W, covers=True), self.columns.run
        part = weigh.some(slice(1, 4))                                                               # (the same memory)
        apply, now = lambda w, v: torch.einsum("jrk,jikc->jirc", w, v), W.clone()
        for covered, new in (({1: 0, 3: 2}, (1, 3)), ({0: 1, 3: 0, 4: 2}, (0, 4)), ({0: 1, 3: 2}, (3,)), ({}, ()), ({2: 1}, (2,))):       # job: row of the table; those that are others than before
            table, before, rows = self.draw(3, 30, 28), now, np.full(5, -1)                          # (a table can have more columns)
            now, changed = W.clone(), np.zeros(5, bool)
            changed[list(new)] = True
            for job, row in covered.items():
                rows[job], now[job] = row, table[row, :, :25] if job in new else before[job]
            some = weigh.others(rows, changed)
            weigh.cover(run, torch.from_numpy(some).cuda(), table)
            torch.testing.assert_close(weigh.matrix, now, rtol=0, atol=0)
            torch.testing.assert_close(weigh(x, torch.empty((5, 6, 30, 3), device="cuda")), apply(now, x), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(part(x[1:4].contiguous(), torch.empty((3, 6, 30, 3), device="cuda")), apply(now[1:4], x[1:4]), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(torch.bmm(x.view(5, 6, 75), weigh.ending(4)).view(5, 6, 4, 3), apply(now[:, 26:], x), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(W, given, rtol=0, atol=0)                                         # the given matrices stay

    def test_columns_arranged_by_the_kernel_are_those_of_the_product(self):
        op, places, wide = self.columns, 30, 5
        W, held = self.draw(6, places, 25), self.draw(6, op.numbers, 25, 3)
        for weigh in (Weigh(W), Weigh(W, covers=True), Weigh(W[:3], of=slice(2, 5))):
            a, b = (torch.full((weigh.jobs, places, op.stride, 4), 7., device="cuda") for _ in range(2))
            whole, last = op.arranged(weigh, held, a), op.arranged(weigh, held, b, wide)
            torch.testing.assert_close(b[..., :3], a[..., :3], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(last, whole[:, :, places - wide:], rtol=1e-5, atol=1e-6)

    def test_a_reader_of_one_direction_gets_what_is_sent_there(self):
        """Random places and directions through the lists of the operators (Senders, kernel read), several operators in one state, against the operators' outgoing nodes."""
        ops = [self.columns, Columns.uniform(NZ, NPHI, AO, AI), self.near, self.near_tinted, lobe(self.coat, .02, most=0), Nodes(NZ, NPHI, 4, 6)]
        self.assertGreater(ops[4].near["columns"], 0)                          # the base of the coat is no direction node
        for op in ops[:5]:
            self.assertLess(op.near["length"], 600)                             # of 3136 incident nodes
            self.assertEqual(op.near["colours"], 3 if op is self.near_tinted else 1)
        rows, n = 3, 6000
        held = [self.draw(rows, op.leaving, 25, 3) ** 3 for op in ops]
        numbers, sizes = torch.cat([z.reshape(-1, 3) for z in held]), [z.numel() for z in held]
        rests, beside = [0] * (len(ops) * rows), ops[4].rest(held[4])
        rests[4 * rows:5 * rows] = [r * beside[0].numel() for r in range(rows)]
        senders, index = Senders(ops, self.columns.run), lambda v, t=torch.int32: torch.as_tensor(v, dtype=t, device="cuda")
        starts = [sum(sizes[:k]) + r * sizes[k] // rows for k in range(len(ops)) for r in range(rows)]
        volume = torch.tensor([.5, 1, 1, 1, .5], device="cuda") / 4
        volume = (volume[:, None] * volume[None]).reshape(1, 25)
        area = self.draw(len(ops) * rows) + .5
        row, bins, q = (self.draw(n) * len(ops) * rows).int().contiguous(), (self.draw(n) * NB).int(), self.draw(n, 4)
        row[:10] = -1                                                           # nothing is asked there
        reads = self.columns.run.struct("Reads", row=row, bin=bins, q=q, op=index([k for k in range(len(ops)) for _ in range(rows)]), begins=index(starts, torch.int64), numbers=numbers,
                                        rest=beside.contiguous(), rests=index(rests, torch.int64), per=1 / area, at_place=(1 / volume).contiguous(), S=5, own=0)
        got = torch.full((n, 3), 7., device="cuda")
        self.columns.run.read(n, senders.data, reads, got)
        self.assertTrue(bool((got[:10] == 7).all()))
        # the same from the outgoing nodes: bilinear in space and direction, a node's radiance is its flux over its measure
        flux = torch.cat([op.table(z, torch.empty((rows, NB, 25, AO * AO, 3), device="cuda")) for op, z in zip(ops, held)])
        measure = (math.pi * node_shares(NZ, NPHI, AO)).float().view(NZ, 1, -1).expand(-1, NPHI, -1).reshape(NB, 1, -1) * volume[..., None]
        L = flux / measure[None, ..., None] / area[:, None, None, None, None]

        def around(x, size):
            low = (x * (size - 1)).long().clamp_max(size - 2)
            return low, x * (size - 1) - low
        (u, fu), (v, fv), (z, fz), (t, ft) = (around(q[:, k], size) for k, size in enumerate((5, 5, AO, AO)))
        want = torch.zeros((n, 3), device="cuda")
        for a in range(16):
            i, j, k, m = a >> 3, a >> 2 & 1, a >> 1 & 1, a & 1
            w = (fu if i else 1 - fu) * (fv if j else 1 - fv) * (fz if k else 1 - fz) * (ft if m else 1 - ft)
            want += w[:, None] * L[row.clamp_min(0).long(), bins.long(), (u + i) * 5 + v + j, (z + k) * AO + t + m]
        op_of = torch.div(row, rows, rounding_mode="floor")
        for k, rtol in enumerate((1e-5, 1e-5, .02, .02, .02, 1e-5)):                 # (a mirror's lists leave out what is below its tolerance)
            on = op_of == k
            self.assertLess(off(got[on], want[on]), rtol)


if __name__ == "__main__":
    unittest.main()
