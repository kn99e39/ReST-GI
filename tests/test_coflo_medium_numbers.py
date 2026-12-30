"""The boundary of a medium on split states: the numbers that its compiled response tells apart (coflo.transport.medium_factor), direction nodes on
lattices of their own for the light that crosses it (coflo.transport.lobes.Nodes), and every step of a composition on them against the dense states."""
import unittest
from types import SimpleNamespace

import drjit as dr
import mitsuba as mi
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.compose import coflo_total, explicit_total
from coflo.transport.field import FunctionalField
from coflo.transport.link_coupling import scene_coupling
from coflo.transport.lobes import Columns, Nodes
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.medium import AtomMediumOperator, AtomScatterKernel
from coflo.transport.medium_factor import CompiledMedium
from coflo.transport.operator import AngularCompiler, SpatialWeights, rotation_operators
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator
from coflo.transport.readout import assemble_values
from coflo.transport.split_states import INCIDENT, OUTGOING, SplitField, SplitResponse
from tests.test_coflo_links import CUBE, FLIP, pose
from tests.test_coflo_split_states import LINKS, RHO, diffuse, glossy, materials, reading_points, spread_of

DT = torch.float64
RADIUS, CENTRE, SIGMA = .3, (.5, .4, .9), [3., 5., 9.]


class Ball:
    """What a compiled medium asks of an adapter: rays against the ball alone."""

    def __init__(self, spec):
        self.scene = mi.load_dict(dict(type="scene", ball=dict(type="sphere", center=list(CENTRE), radius=RADIUS)))
        self.spec = spec

    def shape_index(self, si):
        return dr.select(si.is_valid(), mi.UInt32(self.spec), mi.UInt32(0))


def with_medium(car):
    """The materials of the split states' room, with a ball of medium."""
    plain, ball = materials(car), car.patch_surface == car.index["ball"]

    def group_scale(patch, q):
        group, scale = plain(patch, q)
        return torch.where(ball[patch], -1, group), scale
    return group_scale


def relative(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class MediumNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = lambda name, kind, m, size: SurfaceSpec(name, kind, tuple(float(v) for v in m.reshape(-1)), size)
        cls.car = car = SurfaceCarrier([
            spec("floor", "rect", pose(1., (0., 0., 0.)), .5), spec("ceiling", "rect", pose(1., (0., 0., 2.), FLIP), .5),
            spec("cube", "box", CUBE, .3), spec("ball", "sphere", pose(RADIUS, CENTRE), .3)], device="cuda")
        torch.manual_seed(0)
        lobe = AngularCompiler(car.nz, car.nphi, 7, 11).compile([glossy], 256, seed=1)
        cls.ops = rotation_operators({0: diffuse(car, RHO[0]), 1: lobe, 2: diffuse(car, RHO[2])}, car)
        cls.spatial = SpatialWeights(car, 7, 5, with_medium(car), per_node=64, seed=2, stratified=True)
        kernel = AtomScatterKernel(nb=car.NB, hidden=32, patch_hidden=16).cuda()
        with torch.no_grad():
            for head in (kernel.patch, kernel.bin, kernel.node):
                head[-1].weight.normal_(0, .1)
        ball = car.index["ball"]
        cls.operator = AtomMediumOperator(car, ball, kernel, torch.linalg.inv(car.rest_pose("ball")), SIGMA, address_product=True)
        cls.small = dict(inward=(6, 12), outward=(5, 8), per_address=1)
        cls.medium = CompiledMedium(cls.operator, Ball(ball), **cls.small)
        cls.response = SplitResponse(car, cls.ops, cls.spatial, reduce=1e-9, domains=(cls.medium,))
        cls.adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        cls.coupling = scene_coupling(cls.adapter, car, ordered=True, **LINKS)

    def state(self, seed=1):
        g, x = torch.Generator(device="cuda").manual_seed(seed), FunctionalField(self.car, *INCIDENT)
        x.values = torch.rand(x.values.shape, generator=g, device="cuda") ** 3
        return x

    def split_state(self, dense, response=None):
        """A dense incident state on the patches of a split response."""
        out = (response or self.response).incident()
        flat, _, held = spread_of(out.split, dense)
        out.flat[:] = flat
        for a, b in zip(out.held, held):
            a[:] = b
        return out

    def close(self, state, dense, rtol):
        flat, _, held = spread_of(state.split, dense)
        for a, b in ((state.flat, flat), *zip(state.held, held)):
            torch.testing.assert_close(a, b, rtol=0, atol=rtol * float(b.abs().max()))

    def rows(self, field):
        return field.values.view(self.car.NP, -1, 3)[self.medium.patches].reshape(-1, 3)

    def test_the_boundary_holds_the_numbers_of_the_medium(self):
        split, (scattered, across) = self.response.split, self.medium.forms
        self.assertEqual(len(split.full_patches), 0)
        self.assertTrue(self.response.holds(self.medium))
        self.assertFalse(self.response.holds(self.operator))
        self.assertTrue(torch.equal(split.parts[-1].patches, self.medium.patches))
        self.assertLess(scattered.numbers, 6 * 12 + 1)                          # not more than the rays of the factor have directions
        self.assertLess(scattered.leaving, 5 * 8 + 1)
        x, y = self.response.incident(), self.response.outgoing()
        self.assertEqual(x.of(scattered).shape, (len(self.medium.patches), scattered.numbers, 49, 3))
        self.assertEqual(y.of(scattered).shape, (len(self.medium.patches), scattered.leaving, 25, 3))
        self.assertEqual((x.of(across).shape[1], y.of(across).shape[1]), (self.car.NB * 16, self.car.NB * 36))
        with self.assertRaises(TypeError):
            scattered.dense()
        # without the medium's response the boundary keeps the direction
        plain = SplitResponse(self.car, self.ops, self.spatial, domains=(self.operator, None))
        self.assertTrue(torch.equal(plain.split.full_patches, self.medium.patches))

    def test_what_no_camera_reads_holds_the_flux_alone(self):
        """SplitResponse(unseen=): the glossy patches among them answer as at any price, the others as at the price that is asked; the boundary of a domain that can answer flux with flux is flat, and what it sends is added to
        the state, on patches also that the state knew as dark. Without a price nobody is concerned."""
        car, ball, x = self.car, torch.nonzero(self.car.patch_surface == self.car.index["ball"])[:, 0], self.state()
        M = torch.rand((1, len(ball) * 25, len(ball) * 49), generator=torch.Generator(device="cuda").manual_seed(4), device="cuda")
        domain = SimpleNamespace(patches=ball, interface="state", by_flux=lambda: M)
        make = lambda unseen, price=0.: SplitResponse(car, self.ops, self.spatial, reduce=1e-9, domains=(domain,), price=price, unseen=unseen)
        glossy_ones = make(None).split.lobed_patches
        unseen = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        unseen[ball], unseen[glossy_ones[::2]] = True, True
        some, whole, dear = make(unseen), make(None), make(None, 1e3)
        self.assertTrue(torch.equal(some.split.lobed_patches.sort().values, glossy_ones[1::2].sort().values))
        self.assertTrue(some.holds(domain) and not whole.holds(domain) and len(some.split.full_patches) == 0 and torch.equal(whole.split.full_patches, ball))
        self.assertFalse(make(unseen, None).holds(domain))
        out = some.respond(self.split_state(x, some))
        surfaces = lambda r, y: r.split.row[(few := unseen & (car.patch_surface != car.index["ball"])).nonzero()[:, 0]]
        torch.testing.assert_close(out.flat[surfaces(some, out)], dear.respond(self.split_state(x, dear)).flat[surfaces(dear, None)])
        rows, light = some.split.row[ball], x.values.view(car.NP, car.NB, 49, 49, 3)[ball].sum((1, 3))
        self.assertEqual(float(out.flat[rows].abs().max()), 0.)                     # (no surface answers there)
        out.unlit = torch.ones(car.NP, dtype=torch.bool, device="cuda")
        some.through(domain, self.split_state(x, some), out)
        torch.testing.assert_close(out.flat[rows].reshape(-1, 3), M[0] @ light.reshape(-1, 3).float(), rtol=1e-4, atol=0)
        self.assertTrue(torch.equal(out.unlit, car.patch_surface != car.index["ball"]))

    def test_wide_hats_take_the_light_of_the_narrow_ones(self):
        car, (patch, bins, q) = self.car, reading_points(self.car, 20000)
        flux = torch.rand((len(patch), 3), dtype=DT, device="cuda")
        for coming in (3, 4, 7):
            form = Nodes(car.nz, car.nphi, coming, 6)
            fine, wide = FunctionalField(car, 7, 7), FunctionalField(car, 7, coming)
            for field in (fine, wide):
                field.add(patch, bins, q, flux)
            x = fine.values.view(car.NP, car.NB, 49, 49, 3).transpose(2, 3).reshape(car.NP, -1, 49, 3)
            want = wide.values.view(car.NP, car.NB, 49, coming ** 2, 3).transpose(2, 3).reshape(car.NP, -1, 49, 3)
            torch.testing.assert_close(form.encode(x), want, rtol=0, atol=2e-6 * float(want.max()))
        for coming, going in ((5, 6), (4, 5)):
            with self.assertRaises(ValueError):
                Nodes(car.nz, car.nphi, coming, going)

    def test_between_wide_nodes_the_light_is_linear(self):
        """What the wide nodes send, written on the narrow ones, is the same function of the direction."""
        car, (patch, bins, q) = self.car, reading_points(self.car, 20000, 5)
        for going in (3, 6, 11):
            form, wide = Nodes(car.nz, car.nphi, 4, going), FunctionalField(car, 5, going)
            wide.values = torch.rand(wide.values.shape, device="cuda")
            held = wide.values.view(car.NP, car.NB, 25, going ** 2, 3).transpose(2, 3).reshape(car.NP, -1, 25, 3)
            fine = FunctionalField(car, 5, 11)
            form.table(held, fine.values.view(car.NP, car.NB, 25, 121, 3))
            want = wide.radiance(patch, bins, q)
            torch.testing.assert_close(fine.radiance(patch, bins, q), want, rtol=0, atol=1e-5 * float(want.max()))
            before = fine.values.clone()
            form.table(held, fine.values.view(car.NP, car.NB, 25, 121, 3), add=True)
            torch.testing.assert_close(fine.values, 2 * before, rtol=1e-5, atol=0)

    def test_the_medium_gives_on_its_numbers_what_it_gives_on_directions(self):
        x = self.state()
        s = self.split_state(x)
        for terms in (("scattered",), ("ballistic",), ("scattered", "ballistic")):
            want = self.medium(x, FunctionalField(self.car, *OUTGOING), terms=terms)
            got = self.medium.respond(s, self.response.outgoing(), terms=terms).dense()
            self.assertGreater(float(want.values.abs().sum()), 0.)
            torch.testing.assert_close(got.values, want.values, rtol=0, atol=2e-5 * float(want.values.abs().max()))

    def test_few_numbers_say_what_many_say(self):
        """Against bases that leave next to nothing out, for light from everywhere and for light from a lamp."""
        fine = CompiledMedium(self.operator, Ball(self.car.index["ball"]), directions=1e-4, parts=1e-5, **self.small)
        self.assertGreater(fine.forms[0].numbers, self.medium.forms[0].numbers)
        lamp = self.coupling.source()
        for x in (self.state(), lamp):
            got, want = (self.rows(m(x, FunctionalField(self.car, *OUTGOING), terms=("scattered",))) for m in (self.medium, fine))
            self.assertLess(relative(got, want), .02)
        self.assertLess(self.medium.scatter.nbytes(), .5 * fine.scatter.nbytes())

    def test_the_coupling_from_and_to_the_boundary_equals_the_tensor_path(self):
        out = SplitField(self.response.split, *OUTGOING)
        out.values[:] = torch.rand(out.values.shape, generator=torch.Generator(device="cuda").manual_seed(4), device="cuda") ** 3
        want, got = self.coupling.apply(out.dense()), self.coupling.apply(out)
        self.close(got, want, 1e-4)
        self.assertGreater(float(got.of(self.medium.forms[1]).sum()), 0.)
        # what leaves the boundary alone
        out.values.zero_()
        for form in self.medium.forms:
            out.of(form).uniform_()
        self.close(self.coupling.apply(out), self.coupling.apply(out.dense()), 1e-4)

    def test_the_read_state_on_the_boundary_equals_the_dense_one(self):
        car, r, x = self.car, self.response, self.state()
        s, (patch, bins, q) = self.split_state(x), reading_points(car, 40000)
        for terms in (("scattered",), ("scattered", "ballistic")):              # for a reader that goes on through the medium itself, and for another
            for poles in (False, True):
                dense = MaterialReadout(car, self.spatial).respond(x, self.ops)
                self.medium(x, dense.base, terms=terms)
                split = r.readout().respond(s)
                self.medium.respond(s, split, terms=terms)
                want, got = (f.assemble(poles=poles).radiance(patch, bins, q) for f in (dense, split))
                on = torch.isin(patch, self.medium.patches)
                torch.testing.assert_close(got, want, rtol=1e-3, atol=3e-5 * float(want.max()))
                torch.testing.assert_close(got[on], want[on], rtol=1e-3, atol=1e-4 * float(want[on].abs().max()))
        # an outgoing state's own light there, as a reader takes the first order from it
        for poles in (False, True):
            want = self.rows(self.medium(x, FunctionalField(car, *OUTGOING), terms=("scattered",)))
            assemble_values(want, car, (5, 5, 11, 11), patches=self.medium.patches, poles=poles)
            state = self.medium.respond(s, r.outgoing())
            got = r.readout().boundary(state, self.medium, poles)
            torch.testing.assert_close(got, want, rtol=0, atol=3e-5 * float(want.max()))
        with self.assertRaises(KeyError):
            r.readout().respond(s).of(Columns.uniform(car.nz, car.nphi, 11, 7))

    def test_the_composition_with_a_medium_equals_the_dense_one(self):
        car = self.car
        torch.manual_seed(3)
        net = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        geometry = (LocalGeometry(car, torch.rand((car.NP, 16), device="cuda")), self.coupling.rel)
        common = dict(launches=1, packets=1, seed=5, coupling=self.coupling, medium=self.medium)
        patch, bins, q = reading_points(car, 40000, 9)
        on = torch.isin(patch, self.medium.patches)
        for total, kw in ((coflo_total, dict(generator=net, geometry=geometry)), (coflo_total, dict(generator=None, geometry=None)), (explicit_total, dict(orders=4))):
            for continued in (True, False):
                first = {}

                def dense_q(state):
                    first["dense"] = assemble_values(self.rows(state).clone(), car, (5, 5, 11, 11), patches=self.medium.patches)

                read, late = MaterialReadout(car, self.spatial), self.response.readout()
                dense, _ = total(self.adapter, car, self.ops, self.spatial, read=read, continued=continued, emit_q=dense_q, **common, **kw)
                split, _ = total(self.adapter, car, None, None, read=late, states=self.response, continued=continued,
                                 emit_q=lambda state: first.update(split=late.boundary(state, self.medium)), **common, **kw)
                want, got = (f.assemble().radiance(patch, bins, q) for f in (dense, split))
                self.assertGreater(float(want[on].mean()), 0.)
                torch.testing.assert_close(got, want, rtol=1e-3, atol=3e-5 * float(want.max()))
                torch.testing.assert_close(got[on], want[on], rtol=1e-3, atol=2e-4 * float(want[on].abs().max()))
                if continued:                                                   # (else the dense q holds the light that crosses as well)
                    torch.testing.assert_close(first["split"], first["dense"], rtol=0, atol=3e-5 * float(first["dense"].max()))


if __name__ == "__main__":
    unittest.main()
