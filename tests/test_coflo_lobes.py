"""The numbers that a response tells apart of its light (coflo.transport.lobes): both forms of an operator against the dense product."""
import math
import unittest
from types import SimpleNamespace

import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.transport.lobes import Columns, Mirror, Weigh, lobe, node_shares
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


def off(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class LobesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        make = lambda f: RotationOperator(AngularCompiler(NZ, NPHI, AI, AO).compile([f], 1024, seed=1), NZ, NPHI)
        cls.glossy, cls.mirror, cls.tinted = make(reflect(12)), make(reflect(4000)), make(reflect(4000, TINT))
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

    def test_light_is_added_to_numbers_that_are_there(self):
        x = self.draw(3, NB * AI * AI, 49, 3)
        for op in (self.columns, self.near):
            z = self.draw(3, op.numbers, 49, 3)
            want = z + op.encode(x)
            op.add(x, z)
            self.assertLess(off(z, want), 1e-6)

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

    def test_a_reader_of_one_direction_gets_what_is_sent_there(self):
        """The sums over the lists of a cell of outgoing directions (near, arranged), at the cells' corners and in every sector, against the operator."""
        for op, rtol in ((self.columns, 1e-5), (Columns.uniform(NZ, NPHI, AO, AI), 1e-5), (self.near, .02), (self.near_tinted, .02)):
            K, near = op.dense().float(), op.near
            self.assertLess(near["length"], 600)                                # of 3136 incident nodes
            self.assertEqual(near["colours"], 3 if op is self.near_tinted else 1)
            x = self.draw(2, NB * AI * AI, 25, 3) ** 3
            places = self.draw(30, 25)
            weigh = Weigh(places.expand(2, -1, -1))
            held = torch.empty((2, 30, op.stride, 4), device="cuda")
            op.arranged(weigh, op.encode(x), held)
            held = held[..., :3]
            want = torch.einsum("coi,pikc,rk->proc", K, x, places)               # [patches, places, outgoing nodes, 3]
            m = (math.pi * node_shares(NZ, NPHI, AO)).float()
            first, code = near["first"].long(), near["of"].long()
            node, turn, cells = code & 0xffff, code >> 16, len(first) - 1
            cell = torch.repeat_interleave(torch.arange(cells, device="cuda"), torch.diff(first))
            ring, i, j = torch.div(cell, (AO - 1) ** 2, rounding_mode="floor"), torch.div(cell % (AO - 1) ** 2, AO - 1, rounding_mode="floor"), cell % (AO - 1)
            got, true = [], []
            for sector in (0, 5, 15):
                at = node + (turn + sector) % NPHI * torch.where(node < near["nodes"], AI * AI, near["columns"])
                for corner, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                    share = near["share"][:, :, corner].expand(-1, 3)
                    sums = torch.zeros((cells, 2, 30, 3), device="cuda").index_add_(0, cell, share[:, None, None] * held[:, :, at].permute(2, 0, 1, 3))
                    c = torch.arange(cells, device="cuda")
                    r, u, v = torch.div(c, (AO - 1) ** 2, rounding_mode="floor"), torch.div(c % (AO - 1) ** 2, AO - 1, rounding_mode="floor") + a, c % (AO - 1) + b
                    got.append(sums.permute(1, 2, 0, 3))
                    true.append(want[:, :, (r * NPHI + sector) * AO * AO + u * AO + v] / m[r * AO * AO + u * AO + v][:, None])
            self.assertLess(off(torch.cat(got, 2), torch.cat(true, 2)), rtol)


if __name__ == "__main__":
    unittest.main()
