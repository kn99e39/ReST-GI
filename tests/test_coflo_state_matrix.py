"""Responses of objects from state to state that are made once and kept: the paths through a dielectric object
(coflo.transport.domain_factor), the crossing and the scattered response of a medium (coflo.transport.medium_factor), and the
drawn matrix under them (coflo.transport.state_matrix)."""
import math
import unittest

import mitsuba as mi
import numpy as np
import torch

from tests.test_coflo_transport_b1 import HAVE_CUDA

if HAVE_CUDA:
    from coflo.geometry.convex import Domain, Rigid
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.materials.dielectric import PhysK
    from coflo.physical.optical_scene import OpticalSceneAdapter
    from coflo.transport.dielectric import propagate_atoms
    from coflo.transport.domain import DielectricOperator
    from coflo.transport.domain_factor import CompiledDomain
    from coflo.transport.field import FunctionalField
    from coflo.transport.lobes import node_shares
    from coflo.transport.medium import AtomMediumOperator, AtomScatterKernel
    from coflo.transport.medium_factor import CompiledMedium, compiled_medium
    from coflo.transport.split_states import SplitField, StateSplit
    from coflo.transport.state_matrix import StateMatrix
    from tests.test_coflo_dielectric_roulette import atoms
    from tests.test_coflo_medium_through import SIGMA, scene_with_ball
    from tests.test_coflo_mesh_domain import R

RADIUS, CENTRE = .4, (.2, -.1, .3)
DT = torch.float64


def ball_room(centre=CENTRE):
    """A floor and a ball as surfaces."""
    m = np.diag([RADIUS] * 3 + [1.])
    m[:3, 3] = centre
    floor = np.eye(4)
    floor[2, 3] = -1
    spec = lambda name, kind, pose, size: SurfaceSpec(name, kind, tuple(float(v) for v in pose.reshape(-1)), size)
    return SurfaceCarrier([spec("floor", "rect", floor, .5), spec("ball", "sphere", m, .2)], device="cuda")


def random_state(car, patches, seed=5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    f = FunctionalField(car, 7, 7)
    v = f.values.view(car.NP, -1, 3)
    v[patches] = torch.rand(v[patches].shape, generator=g, device="cuda", dtype=v.dtype)
    return f


def even_state(car, patches):
    """The incident state of the radiance one from every direction, on these patches."""
    f = FunctionalField(car, 7, 7)
    measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(car.NP, car.NB, 1, 1).float()
    f.values.view(car.NP, car.NB, -1, 3)[patches] = (f._node_volume.float().view(1, 1, -1, 1) * measure)[patches]
    return f


def per_patch(field, patches):
    return field.values.view(field.carrier.NP, -1, 3)[patches].double().sum(1)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestDrawnMatrix(unittest.TestCase):
    def test_paths_that_carry_little_stand_for_others_of_their_kind(self):
        """Straight through a ball that lets little light pass, with the faint paths thinned and with all of them."""
        car, sigma = ball_room(), torch.tensor([2., 6., 18.], dtype=DT, device="cuda")
        ball, centre = torch.nonzero(car.patch_surface == 1)[:, 0], torch.tensor(CENTRE, dtype=DT, device="cuda")

        def straight(point, travel, number, gen):
            chord = -2 * ((point - centre) * travel).sum(1)
            on = torch.nonzero(chord > 0)[:, 0]
            patch, bins, q, _ = car.address(torch.ones_like(on), point[on] + chord[on, None] * travel[on], travel[on])
            return on, (patch, bins, q), torch.exp(-chord[on, None] * sigma)
        a = 2 * RADIUS * sigma
        share = 2 * (1 - (1 + a) * torch.exp(-a)) / a ** 2                          # that crosses, of an even illumination
        x, made = even_state(car, ball), []
        for least in (0., .5):
            m = StateMatrix(car, ball, straight, each=1., ends=1, least=least)
            made.append((m.entries, per_patch(m(x, FunctionalField(car, 5, 11)), ball)))
            torch.testing.assert_close(made[-1][1].sum(0) / per_patch(x, ball).sum(0), share, rtol=.01, atol=0)
        (all_, a), (few, b) = made
        self.assertLess(few, .6 * all_)
        self.assertLess(float((a - b).abs().sum() / a.sum()), .02)
        # a matrix with fewer paths than nodes gives the same light as well
        m = StateMatrix(car, ball, straight, most=x.values.view(car.NP, -1, 3)[ball].numel() // 3 // 2, ends=1)
        self.assertLess(m.paths, .51 * m.nodes)
        torch.testing.assert_close(per_patch(m(x, FunctionalField(car, 5, 11)), ball).sum(0) / per_patch(x, ball).sum(0), share, rtol=.01, atol=0)
        # on lattices of another size, with a patch's direction nodes before its spatial ones
        m = StateMatrix(car, ball, straight, ends=4, nodes=((7, 4), (5, 6)), by_direction=True)
        light, out = FunctionalField(car, 7, 4), torch.zeros((len(ball) * car.NB * 25 * 36, 3), device="cuda")
        measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(car.NP, car.NB, 1, 1).float()
        light = (light._node_volume.float().view(1, 1, -1, 1) * measure).expand(-1, -1, -1, 3)[ball].reshape(len(ball), car.NB, 49, 16, 3)
        m.add(light.transpose(2, 3).reshape(-1, 3).contiguous(), out)
        got = out.view(len(ball), -1, 3).double().sum(1)
        torch.testing.assert_close(got.sum(0) / light.double().sum((0, 1, 2, 3)), share, rtol=.01, atol=0)
        self.assertLess(float((got - a).abs().sum() / a.sum()), .02)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestGlass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = ball_room()
        cls.dom = Domain("SPH", [("ball", (0, 0, 0), RADIUS)], faces=["sphere"], sigma_a=(.4, .1, 0.), device="cuda")
        cls.ball = torch.nonzero(cls.car.patch_surface == 1)[:, 0]
        cls.incident = random_state(cls.car, cls.ball)

    def operator(self, car, centre=CENTRE, **settings):
        return DielectricOperator(car, 1, self.dom, Rigid(None, centre, device="cuda"), PhysK(self.dom), max_internal_hits=16,
                                  interface="state", **settings)

    def test_the_kept_paths_give_what_the_sampled_operator_gives(self):
        kept = CompiledDomain(self.operator(self.car, roulette=.1, rest=1e-3))
        got = kept(self.incident, FunctionalField(self.car, 5, 11))
        want = self.operator(self.car)(self.incident, FunctionalField(self.car, 5, 11), launches=8, packets=1 << 19, seed=3)
        a, b = per_patch(got, self.ball), per_patch(want, self.ball)
        torch.testing.assert_close(a.sum(0), b.sum(0), rtol=3e-3, atol=0)           # .. of all light, in each channel (absorption)
        self.assertLess(float((a - b).abs().sum() / b.sum()), .02)                  # .. where it leaves
        bins = lambda f: f.values.view(self.car.NP, self.car.NB, -1, 3)[self.ball].double().sum((0, 2))
        self.assertLess(float((bins(got) - bins(want)).abs().sum() / b.sum()), .02)    # .. and in which directions
        self.assertEqual(float(got.values.view(self.car.NP, -1)[self.car.patch_surface == 0].abs().max()), 0.)
        # a second application gives the same numbers, and it is linear
        twice = FunctionalField(self.car, 5, 11)
        kept(self.incident, kept(self.incident, twice))
        torch.testing.assert_close(twice.values, 2 * got.values, rtol=1e-5, atol=1e-6 * float(got.values.max()))

    def test_it_belongs_to_the_object_and_not_to_its_pose(self):
        moved = (-.3, .25, .1)
        here = CompiledDomain(self.operator(self.car, roulette=.1), each=.5)
        car = ball_room(moved)
        there = CompiledDomain(self.operator(car, moved, roulette=.1), each=.5)
        a, b = (m(FunctionalField(c, 7, 7, values=self.incident.values), FunctionalField(c, 5, 11)).values for m, c in ((here, self.car), (there, car)))
        # the same paths up to the rounding of their points, which moves a few of them over the border of a patch or a bin
        self.assertLess(float((a - b).abs().sum() / a.sum()), 1e-3)

    def test_on_a_split_state_it_works_on_the_rows_with_direction(self):
        split = StateSplit(self.car, self.car.patch_surface == 0)
        x, y = SplitField(split, 7, 7), SplitField(split, 5, 11)
        x.full.values[:] = self.incident.values.view(self.car.NP, -1, 3)[self.ball].reshape(-1, 3)
        kept = CompiledDomain(self.operator(self.car, roulette=.1), each=.5)
        want = kept(self.incident, FunctionalField(self.car, 5, 11))
        kept(x.full, y.full)
        torch.testing.assert_close(y.full.values, want.values.view(self.car.NP, -1, 3)[self.ball].reshape(-1, 3), rtol=0, atol=1e-6)
        double = FunctionalField(self.car, 5, 11, dtype=DT)                         # a state of another type takes the sum as well
        kept(self.incident, double)
        torch.testing.assert_close(double.values.float(), want.values, rtol=0, atol=1e-6)

    def test_for_who_holds_the_flux_alone(self):
        """by_flux: what comes out at every node of light that arrives evenly from all directions, another amount at every node of the boundary, is that of the whole matrix summed over the directions."""
        kept, P = CompiledDomain(self.operator(self.car, roulette=.1), each=.5), len(self.ball)
        amount = torch.rand((P * 49, 3), generator=torch.Generator(device="cuda").manual_seed(2), device="cuda")
        share = node_shares(self.car.nz, self.car.nphi, 7).view(self.car.nz, 1, 1, 49).expand(-1, self.car.nphi, 49, -1).reshape(self.car.NB, 49, 49)
        x = FunctionalField(self.car, 7, 7)
        x.values.view(self.car.NP, self.car.NB, 49, 49, 3)[self.ball] = (amount.view(P, 1, 49, 1, 3) * share[None, ..., None]).to(x.values.dtype)
        want = kept(x, FunctionalField(self.car, 5, 11)).values.view(self.car.NP, self.car.NB, 25, 121, 3)[self.ball].sum((1, 3)).view(-1, 3).float()
        M = kept.by_flux()
        self.assertEqual(M.shape, (3, P * 25, P * 49))                              # (this glass takes of every channel another share)
        got = torch.einsum("coi,ic->oc", M, amount)
        torch.testing.assert_close(got, want, rtol=0, atol=2e-5 * float(want.max()))

    def test_the_end_of_the_propagation_and_the_atoms_of_the_exits(self):
        n, start = 100000, atoms(100000, 5)
        paths = lambda rest, seen: propagate_atoms(self.dom, PhysK(self.dom), start, torch.Generator(device="cuda").manual_seed(9), seen,
                                                   max_internal_hits=64, roulette=.1, rest=rest)
        carried = torch.zeros((n, 3), dtype=DT, device="cuda")
        orders = []

        def seen(batch):
            orders.append(batch.order)
            at = torch.arange(n, device="cuda") if batch.index is None else batch.index
            self.assertEqual(len(at), len(batch.atoms.flux))
            carried.index_add_(0, at, batch.atoms.flux)
        whole = paths(0., lambda batch: None)
        led = paths(.01, seen)
        self.assertLess(led.orders, whole.orders)                                   # it ends sooner ..
        self.assertLess(float((led.trapped / led.input).max()), .011)               # .. with this share still inside
        self.assertLess(led.report()["closure_rel"], 1e-12)
        torch.testing.assert_close(carried.sum(0), led.exit.sum(0), rtol=1e-9, atol=0)
        # an atom's exits carry about what it brought in: they are booked on the right atom
        lossless = carried[:, 2] / start.flux[:, 2]
        self.assertGreater(float(((lossless - 1).abs() < .1).double().mean()), .9)
        with self.assertRaises(ValueError):
            propagate_atoms(self.dom, PhysK(self.dom), start, None, seen, rest=.01)

    def test_atoms_in_even_steps_of_the_flux_vary_less(self):
        def spread(**settings):
            op = self.operator(self.car, state_atoms=40000, roulette=.1, **settings)
            runs = torch.stack([per_patch(op(self.incident, FunctionalField(self.car, 5, 11), launches=1, packets=1 << 16, seed=s), self.ball)
                                for s in range(8)])
            return float((runs.std(0) / runs.mean(0)).mean()), runs.mean(0)
        (plain, a), (even, b) = spread(), spread(stratified=True)
        self.assertLess(even, .97 * plain)
        self.assertLess(float((a - b).abs().sum() / a.sum()), .02)


@unittest.skipUnless(HAVE_CUDA, "CUDA Mitsuba variant required")
class TestMedium(unittest.TestCase):
    """A ball of medium as a closed mesh, with a kernel that has learned nothing."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.kernel = AtomScatterKernel(hidden=32, patch_hidden=16).cuda()
        with torch.no_grad():
            for head in (cls.kernel.patch, cls.kernel.bin, cls.kernel.node):
                head[-1].weight.normal_(0, .1)
        cls.here = cls.build()

    @classmethod
    def build(cls, pose=None):
        """The ball where the scene has it, or at a rigid pose."""
        adapter = OpticalSceneAdapter(scene_with_ball(), .3, media=dict(b=dict(sigma=SIGMA, albedo=(.9, .8, .6))))
        car = SurfaceCarrier(adapter.specs, device="cuda")
        spec = next(i for i, s in enumerate(adapter.specs) if s.shape_id == "b")
        if pose is not None:
            car.set_pose("b", pose)
            params = mi.traverse(adapter.scene)
            V = np.array(params["b.vertex_positions"], np.float64).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
            params["b.vertex_positions"] = mi.Float(V.ravel())
            params.update()
        to_object = torch.linalg.inv(car.rest_pose("b"))
        op = AtomMediumOperator(car, spec, cls.kernel, to_object, list(SIGMA), address_product=True)
        return adapter, car, op, CompiledMedium(op, adapter, inward=(6, 12), outward=(5, 8), per_address=1)

    def test_light_crosses_with_the_transmittance_of_its_chord(self):
        adapter, car, op, kept = self.here
        ball = op.patches
        x = even_state(car, ball)
        y = kept(x, FunctionalField(car, 5, 11), terms=("ballistic",))
        # of an even illumination the share 2 (1 - (1 + a) exp(-a)) / a^2 crosses a ball, a = 2 sigma radius; through this one with
        # its flat faces .1, .3 and .7 % more (rays drawn on its boundary)
        a = 2 * R * torch.tensor(SIGMA, dtype=DT, device="cuda")
        share = 2 * (1 - (1 + a) * torch.exp(-a)) / a ** 2
        entered = per_patch(x, ball).sum(0)
        torch.testing.assert_close(per_patch(y, ball).sum(0) / entered, share * torch.tensor([1.001, 1.003, 1.007], device="cuda"), rtol=2e-3, atol=0)
        # the sampled operator's own ballistic term, patch by patch and bin by bin, for a state that is not even
        x = random_state(car, ball)
        got, want = kept(x, FunctionalField(car, 5, 11), terms=("ballistic",)), FunctionalField(car, 5, 11)
        op(x, want, adapter=adapter, launches=4, packets=1 << 19, seed=2, terms=("ballistic",))
        cells = lambda f: f.values.view(car.NP, car.NB, -1, 3)[ball].double().sum(2)
        self.assertLess(float((cells(got) - cells(want)).abs().sum() / cells(want).sum()), .06)
        self.assertLess(float((cells(got).sum(1) - cells(want).sum(1)).abs().sum() / cells(want).sum()), .02)

    def test_the_scattered_part_is_linear_hardly_negative_and_keeps_the_kernel_s_flux(self):
        adapter, car, op, kept = self.here
        ball = op.patches
        apply = lambda x, terms=("scattered",): kept(x, FunctionalField(car, 5, 11), terms=terms)
        x = random_state(car, ball)
        y = apply(x)
        self.assertLess(float(-y.values.clamp_max(0).sum() / y.values.sum()), .01)
        self.assertEqual(float(y.values.view(car.NP, -1)[car.patch_surface != op.spec].abs().max()), 0.)
        half = FunctionalField(car, 7, 7, values=.5 * x.values)
        torch.testing.assert_close(apply(half).values, .5 * y.values, rtol=1e-5, atol=1e-7)
        # of an even illumination as much light comes back as the kernel says
        even = even_state(car, ball)
        want = FunctionalField(car, 5, 11)
        op(even, want, adapter=adapter, launches=4, packets=1 << 17, seed=3, terms=("scattered",))
        torch.testing.assert_close(per_patch(apply(even), ball).sum(0), per_patch(want, ball).sum(0), rtol=.01, atol=0)
        both = apply(x, ("scattered", "ballistic"))
        torch.testing.assert_close(both.values, y.values + apply(x, ("ballistic",)).values, rtol=1e-5, atol=1e-7)

    def test_it_belongs_to_the_object_and_not_to_its_pose(self):
        turn = math.radians(40)
        pose = np.array([[math.cos(turn), -math.sin(turn), 0, .4], [math.sin(turn), math.cos(turn), 0, -.6], [0, 0, 1, .3], [0, 0, 0, 1.]])
        _, car, op, kept = self.here
        _, there, _, moved = self.build(pose)
        x = random_state(car, op.patches)
        for terms in (("scattered",), ("ballistic",)):
            a, b = (k(FunctionalField(c, 7, 7, values=x.values), FunctionalField(c, 5, 11), terms=terms).values
                    for k, c in ((kept, car), (moved, there)))
            self.assertLess(float((a - b).abs().sum() / a.sum()), 5e-3)

    def test_a_kernel_of_another_form_keeps_its_sampled_operator(self):
        adapter, car, op, _ = self.here
        plain = AtomMediumOperator(car, op.spec, self.kernel, op.to_object, list(SIGMA))
        self.assertIs(compiled_medium(plain, adapter), plain)
        thick = AtomMediumOperator(car, op.spec, self.kernel, op.to_object, [500.] * 3, address_product=True)
        self.assertIs(compiled_medium(thick, adapter), thick)                       # too many mean free paths for the lattice


if __name__ == "__main__":
    unittest.main()
