"""Dielectric domain: the unbiased early end of atoms (coflo.transport.dielectric.propagate_atoms, roulette) and the
number of atoms the state interface draws (coflo.transport.domain.DielectricOperator, state_atoms)."""

import unittest

import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    from coflo.geometry.convex import Domain, Rigid
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.materials.dielectric import PhysK
    from coflo.transport.dielectric import propagate_atoms
    from coflo.transport.domain import DielectricOperator
    from coflo.transport.field import FunctionalField
    from coflo.transport.state import BoundaryAtoms

CENTRE, RADIUS = (0.2, -0.1, 0.3), 0.4


def atoms(n, seed):
    """Atoms on the unit-free sphere of radius RADIUS (object-local), travelling inward, with random RGB flux."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    unit = lambda: torch.nn.functional.normalize(torch.randn(n, 3, generator=g, device="cuda", dtype=torch.float64), dim=1)
    nrm, d = unit(), unit()
    d = torch.where(((d * nrm).sum(1) > 0)[:, None], -d, d)
    flux = torch.rand(n, 3, generator=g, device="cuda", dtype=torch.float64) + .1
    return BoundaryAtoms(RADIUS * nrm, torch.zeros(n, dtype=torch.long, device="cuda"), d, flux)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestRoulette(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dom = Domain("SPH", [("ball", (0, 0, 0), RADIUS)], faces=["sphere"], sigma_a=(.3, .1, 0.), device="cuda")
        cls.n = 200000
        cls.atoms = atoms(cls.n, 5)

    def run_atoms(self, roulette):
        rows, by_order = [], {}

        def on_exit(batch):
            rows.append(len(batch.atoms.flux))
            by_order[batch.order] = by_order.get(batch.order, 0.) + batch.atoms.flux.sum(0)
        led = propagate_atoms(self.dom, PhysK(self.dom), self.atoms, torch.Generator(device="cuda").manual_seed(9), on_exit,
                              max_internal_hits=16, roulette=roulette)
        return led, rows, by_order

    def test_without_roulette_every_batch_keeps_one_row_per_atom(self):
        led, rows, _ = self.run_atoms(None)
        self.assertEqual(rows, [self.n] * 17)
        self.assertEqual(float(led.roulette.abs().sum()), 0.)

    def test_roulette_keeps_the_exits_in_expectation_with_fewer_rows_and_a_closed_ledger(self):
        full, _, exits_full = self.run_atoms(None)
        for floor, most in ((.1, 4.5), (1., 3.)):
            led, rows, exits = self.run_atoms(floor)
            self.assertLess(sum(rows) / self.n, most)                           # 17 rows per atom without it
            self.assertEqual(rows[0], self.n)
            for order in (0, 1):                                                 # nothing is ended before the first exit
                torch.testing.assert_close(exits[order], exits_full[order], rtol=1e-12, atol=0)
            total, reference = led.exit.sum(0), full.exit.sum(0)
            self.assertLess(float(((total - reference) / reference).abs().max()), 2e-3)
            later, later_full = led.exit[3:].sum(0), full.exit[3:].sum(0)
            self.assertLess(float(((later - later_full) / later_full).abs().max()), .05)
            self.assertLess(led.report()["closure_rel"], 1e-12)                 # input = exits + absorbed + ... + roulette
            self.assertLess(float((led.roulette / led.input).abs().max()), 2e-3)

    def test_values_outside_the_unit_interval_are_refused(self):
        for bad in (0., -1., 1.5):
            with self.assertRaises(ValueError):
                self.run_atoms(bad)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestStateAtoms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = ((RADIUS, 0, 0, CENTRE[0]), (0, RADIUS, 0, CENTRE[1]), (0, 0, RADIUS, CENTRE[2]), (0, 0, 0, 1))
        floor = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -1), (0, 0, 0, 1))
        cls.car = SurfaceCarrier([SurfaceSpec("floor", "rect", floor, 0.5), SurfaceSpec("ball", "sphere", m, 0.2)], device="cuda")
        cls.dom = Domain("SPH", [("ball", (0, 0, 0), RADIUS)], faces=["sphere"], device="cuda")
        cls.rig = Rigid(None, CENTRE, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(5)
        cls.incident = FunctionalField(cls.car, 7, 7)
        v = cls.incident.values.view(cls.car.NP, -1, 3)
        cls.ball = cls.car.patch_surface == 1
        v[cls.ball] = torch.rand(v[cls.ball].shape, generator=g, device="cuda", dtype=v.dtype)

    def apply(self, **settings):
        D = DielectricOperator(self.car, 1, self.dom, self.rig, PhysK(self.dom), max_internal_hits=16, interface="state",
                               **settings)
        drawn, inner = [], D._propagate

        def counted(point, travel, flux, gen, on_exit):
            drawn.append(len(point))
            return inner(point, travel, flux, gen, on_exit)
        D._propagate = counted
        out = D(self.incident, FunctionalField(self.car, 5, 11), launches=4, packets=1 << 16, seed=4)
        return D, drawn, out.values.view(self.car.NP, -1, 3)[self.ball].sum((0, 1)).double()

    def test_the_state_interface_draws_the_given_number_of_atoms(self):
        _, drawn, _ = self.apply()
        self.assertEqual(drawn, [1 << 16] * 4)                                   # launches x packets
        _, drawn, _ = self.apply(state_atoms=30000)
        self.assertEqual(sum(drawn), 30000)
        _, drawn, _ = self.apply(state_atoms=200000)                             # more than a packet: in several launches
        self.assertEqual(len(drawn), 4)
        self.assertEqual(sum(drawn), 200000)

    def test_fewer_atoms_and_roulette_keep_the_flux_on_the_boundary(self):
        _, _, reference = self.apply()
        entered = self.incident.values.view(self.car.NP, -1, 3)[self.ball].sum((0, 1)).double()
        for settings in (dict(state_atoms=60000), dict(state_atoms=60000, roulette=.1)):
            D, _, got = self.apply(**settings)
            self.assertLess(float(((got - reference) / reference).abs().max()), .01)
            self.assertGreater(float((got / entered).min()), .98)                # lossless sphere: what enters leaves


if __name__ == "__main__":
    unittest.main()
