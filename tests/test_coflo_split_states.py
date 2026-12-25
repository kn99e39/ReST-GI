"""States that keep the direction only where a response uses it (coflo.transport.split_states) and the coupling kernel on
them (coflo.transport.coupling_kernel): every step, and the composition as a whole, against the dense states."""
import math
import unittest
from types import SimpleNamespace

import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.tracing import surface_cover
from coflo.training.global_training import global_incident
from coflo.transport.compose import coflo_total, explicit_total
from coflo.transport.exposure import Exposure
from coflo.transport.field import FunctionalField
from coflo.transport.generator import GlobalGenerator
from coflo.transport.link_coupling import LinkCoupling, scene_coupling
from coflo.transport.links_kernels import KernelLinkRelation
from coflo.transport.material_readout import MaterialReadout
from coflo.transport.operator import AngularCompiler, SpatialWeights, apply_response, rotation_operators
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator
from coflo.transport.split_states import (INCIDENT, OUTGOING, ReducedOperator, SpectralOperator, SplitField, SplitResponse,
                                          node_shares, pieces, plan)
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


def spread_of(state, nodes, dense):
    """A dense state's values as a split state's: (flux per node of the flat patches, values of the full ones)."""
    split, car = state.split, state.carrier
    view = dense.values.view(car.NP, car.NB, nodes[0] ** 2, nodes[1] ** 2, 3)
    return view[split.flat_patches].sum((1, 3)), view[split.full_patches].reshape(-1, 3)


class PlanTest(unittest.TestCase):
    def test_pieces_cover_every_place_once(self):
        rows = torch.cat((torch.arange(5, 40), torch.tensor([90, 60, 61, 3]), torch.arange(100, 109)))
        other = torch.cat((torch.arange(0, 20), torch.arange(30, 45), torch.arange(13)))
        seen = torch.zeros(len(rows), dtype=torch.long)
        kinds = set()
        for k, a, b in pieces(rows, other, size=16, shortest=8):
            k_, a_, b_ = (torch.arange(200)[x] if isinstance(x, slice) else x for x in (k, a, b))
            self.assertLessEqual(len(k_), 16)
            self.assertTrue(torch.equal(rows[k_], a_) and torch.equal(other[k_], b_))
            seen[k_] += 1
            kinds.add(type(k))
        self.assertTrue(bool((seen == 1).all()))
        self.assertEqual(kinds, {slice, torch.Tensor})
        self.assertEqual(pieces(rows[:0], other[:0]), [])

    def test_a_plan_writes_the_first_piece_of_a_row_and_adds_the_later_ones(self):
        first, second = torch.arange(0, 12), torch.cat((torch.arange(8, 20), torch.tensor([25, 2])))
        jobs, clear = plan([("a", first, first), ("b", second, torch.arange(len(second)))], 30, "cpu")
        x = {"a": torch.arange(12.) + 1, "b": torch.arange(14.) + 100}
        y = torch.full((30,), -7.)
        for rows in clear:
            y[rows] = 0
        for key, rows, places, fresh in jobs:
            y[rows] = x[key][places] if fresh else y[rows] + x[key][places]
        want = torch.zeros(30).index_add_(0, first, x["a"]).index_add_(0, second, x["b"])
        self.assertTrue(torch.equal(y, want))
        self.assertIn(True, [fresh for *_, fresh in jobs])
        self.assertIn(False, [fresh for *_, fresh in jobs])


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
        cls.exact = SplitResponse(car, cls.ops, cls.spatial, reduce=1e-9)       # leaves nothing out
        cls.adapter = SimpleNamespace(emitters=[(spec("panel", "rect", pose(.3, (0., 0., 1.9), FLIP), .6), (3., 2., 1.))])
        cls.coupling = scene_coupling(cls.adapter, car, ordered=True, **LINKS)

    def state(self, nodes, seed=1):
        """A dense state of random values."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = FunctionalField(self.car, *nodes)
        x.values = torch.rand(x.values.shape, generator=g, device="cuda") ** 3
        return x

    def split_state(self, response, nodes, dense):
        out = SplitField(response.split, *nodes)
        flat, full = spread_of(out, nodes, dense)
        out.flat[:], out.full.values[:] = flat, full
        return out

    def close(self, state, nodes, dense, rtol):
        flat, full = spread_of(state, nodes, dense)
        torch.testing.assert_close(state.flat, flat, rtol=0, atol=rtol * float(flat.max()) if len(flat) else 0)
        if state.full is not None:
            torch.testing.assert_close(state.full.values, full, rtol=0, atol=rtol * float(full.max()))

    def test_the_patches_with_a_directed_group_keep_the_direction(self):
        car, r = self.car, self.exact
        self.assertEqual(set(r.albedo), {0, 2})
        torch.testing.assert_close(r.albedo[0], torch.tensor(RHO[0], dtype=DT, device="cuda"), rtol=1e-5, atol=0)
        full = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        full[r.split.full_patches] = True
        floor, ceiling = (car.patch_surface == car.index[k] for k in ("floor", "ceiling"))
        self.assertTrue(bool(full[floor].all()))
        self.assertFalse(bool(full[~floor & ~ceiling].any()))
        held = self.spatial.groups[1][0]
        held = held[ceiling[held]]                                              # the glossy piece of the ceiling
        self.assertGreater(len(held), 0)
        self.assertTrue(bool(full[held].all()))
        self.assertLess(int(full[ceiling].sum()), int(ceiling.sum()))           # with its neighbours, not the whole face
        # nothing of the light on a state is lost by it
        x = self.state(INCIDENT)
        s = self.split_state(r, INCIDENT, x)
        torch.testing.assert_close(s.total(), x.values.sum(0), rtol=1e-4, atol=0)

    def test_packets_land_as_on_a_dense_state(self):
        car, r = self.car, self.exact
        g = torch.Generator(device="cuda").manual_seed(5)
        patch, bins, q = reading_points(car, 20000)
        flux = torch.rand((len(patch), 3), generator=g, device="cuda")
        dense, split = FunctionalField(car, *INCIDENT), r.incident(moments=True)
        dense.add(patch, bins, q, flux)
        split.add(patch, bins, q, flux)
        self.close(split, INCIDENT, dense, 1e-5)
        net = PersistentGenerator(token=32, rounds=2, K=4).to("cuda").eval()
        torch.testing.assert_close(split.moments.view(car.NP, car.NB, 5, 3), net.moments(dense.values, car.NP, car.NB), rtol=0, atol=1e-4)
        self.assertTrue(torch.equal(split.lit(), torch.isin(r.split.full_patches, patch)))

    def test_responses_equal_those_on_dense_states(self):
        r, x = self.exact, self.state(INCIDENT)
        self.assertIsInstance(r.operators[1], SpectralOperator)                 # every direction kept
        s = self.split_state(r, INCIDENT, x)
        want = apply_response(x, self.ops, self.spatial)
        out = r.respond(s)                                                      # a new state is written
        self.close(out, OUTGOING, want, 2e-5)
        given = self.split_state(r, OUTGOING, self.state(OUTGOING, 7))          # a given one is added to
        before = given.values.clone()
        r.respond(s, given)
        torch.testing.assert_close(given.values, before + out.values, rtol=0, atol=2e-5 * float(given.values.abs().max()))
        # a diffuse patch sends the same radiance in every direction
        torch.testing.assert_close(out.dense().values, want.values, rtol=0, atol=2e-5 * float(want.values.abs().max()))

    def test_patches_without_light_and_hidden_ones_are_left_out(self):
        car, r = self.car, self.exact
        x = self.state(INCIDENT)
        view = x.values.view(car.NP, -1, 3)
        dark = r.split.full_patches[::3]
        view[dark] = 0
        s = self.split_state(r, INCIDENT, x)
        want = r.respond(s)
        got = r.respond(s, sparse=True)
        torch.testing.assert_close(got.values, want.values, rtol=0, atol=1e-6 * float(want.values.abs().max()))
        hidden = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
        hidden[::2] = True
        with s.without(hidden):
            got = r.respond(s)
        self.assertIsNone(s.hidden)
        view[hidden] = 0
        want = r.respond(self.split_state(r, INCIDENT, x))
        torch.testing.assert_close(got.values, want.values, rtol=0, atol=1e-6 * float(want.values.abs().max()))

    def test_an_operator_by_its_singular_directions_is_within_the_tolerance(self):
        car, x, tolerance = self.car, self.state(INCIDENT), .1                  # the lobe of 256 samples a node is noisy
        reduced = SplitResponse(car, self.ops, self.spatial, reduce=tolerance)
        op = reduced.operators[1]
        self.assertIsInstance(op, ReducedOperator)
        self.assertLess(op.encode.shape[1], 392)
        m_out = node_shares(car.nz, car.nphi, 11).view(car.nz, 1, -1).expand(-1, car.nphi, -1).reshape(-1)
        m_in = node_shares(car.nz, car.nphi, 7).view(car.nz, 1, -1).expand(-1, car.nphi, -1).reshape(-1)
        error = op.decode.double() @ op.encode.double().T - self.ops[1].dense().double()
        rho = (self.ops[1].dense().double().sum(1) @ m_in).max()
        size = torch.linalg.matrix_norm(error * m_in.sqrt() / m_out.sqrt()[:, None], 2)
        self.assertLess(float(size.max()), tolerance * math.sqrt(3) * float(rho))   # one basis for the three channels
        self.assertGreater(float(size.max()), .1 * tolerance * float(rho))
        got, want = (r.respond(self.split_state(r, INCIDENT, x)).full.values for r in (reduced, self.exact))
        self.assertLess(float((got - want).norm() / want.norm()), tolerance)

    def test_the_global_state_equals_the_dense_one(self):
        car, r = self.car, self.exact
        torch.manual_seed(3)
        dense, split = self.coupling.source(), self.coupling.source(r.incident(moments=True))
        self.close(split, INCIDENT, dense, 1e-5)
        features = torch.rand((car.NP, 16), device="cuda")
        F, _ = self.coupling.form_factors()
        geometry = self.coupling.patch_geometry(features, ((0., 0., 1.), 1.))
        torch.testing.assert_close(geometry.F, F.to(geometry.F.dtype))
        for net, geo in ((PersistentGenerator(token=32, rounds=2, K=4), (LocalGeometry(car, features), self.coupling.rel)),
                         (GlobalGenerator(), geometry)):
            net = net.to("cuda").eval()
            want = global_incident(net, geo, dense)
            self.assertGreater(float(want.values.abs().sum()), 0.)
            self.close(r.global_incident(net, geo, split), INCIDENT, want, 1e-4)
            net.zero_patches = car.patch_surface == car.index["ball"]           # patches on which E is taken as zero
            E = r.global_incident(net, geo, split)
            self.assertEqual(float(E.marginal(torch.nonzero(net.zero_patches)[:, 0]).abs().max()), 0.)
            self.assertGreater(float(E.values.abs().sum()), 0.)

    def test_the_coupling_kernel_equals_the_tensor_path(self):
        def check(C, split, seed=11):
            car, out = C.car, SplitField(split, *OUTGOING)
            g = torch.Generator(device="cuda").manual_seed(seed)
            out.values[:] = torch.rand(out.values.shape, generator=g, device="cuda") ** 3
            want = C.apply(out.dense())
            got = C.apply(out)
            self.close(got, INCIDENT, want, 2e-5)
            unread = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            unread[split.full_patches[::2]] = True
            unread[split.flat_patches[::3]] = True
            some = C.apply(out, unread=unread)
            read = torch.nonzero(~unread)[:, 0]
            torch.testing.assert_close(some.marginal(read), got.marginal(read), rtol=0, atol=2e-5 * float(want.values.max()) * 49)
            self.assertEqual(float(some.marginal(torch.nonzero(unread)[:, 0]).abs().max()), 0.)
            given = SplitField(split, *INCIDENT)
            given.values.fill_(.5)
            C.apply(out, given)                                                 # added to what is there ..
            torch.testing.assert_close(given.values, got.values + .5, rtol=1e-5, atol=1e-5 * float(got.values.max()))
            C.apply(out, given, over=True)                                      # .. or in its place
            torch.testing.assert_close(given.values, got.values, rtol=0, atol=1e-5 * float(got.values.max()))
        check(self.coupling, self.exact.split)
        # a covered part (an object at rest on the floor), and a mesh with weighted charts
        car, adapter = resting_room(0.)
        cover = Exposure(car, surface_cover(adapter))
        self.assertGreater(len(cover.partial), 0)
        relation = KernelLinkRelation(car, angles=True, ordered=False, exposure=cover, **CFG)
        for kinds in (("ceiling",), ("floor", "cube"), ()):                     # which surfaces keep the direction
            check(LinkCoupling(relation, exposure=cover), self.split_of(car, kinds))
        car = mesh_carrier()
        for kinds in (("ball",), ("floor",)):
            check(LinkCoupling(KernelLinkRelation(car, angles=True, ordered=False, **CFG)), self.split_of(car, kinds))

    def split_of(self, car, directed):
        from coflo.transport.split_states import StateSplit
        flat = torch.ones(car.NP, dtype=torch.bool, device=car.device)
        for name in directed:
            flat[car.patch_surface == car.index[name]] = False
        return StateSplit(car, flat)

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
        s = self.split_state(r, INCIDENT, x)
        patch, bins, q = reading_points(car, 40000)
        for poles in (False, True):
            dense = MaterialReadout(car, self.spatial).respond(x, self.ops).assemble(poles=poles)
            split = r.readout().respond(s).assemble(poles=poles)
            want, got = dense.radiance(patch, bins, q), split.radiance(patch, bins, q)
            torch.testing.assert_close(got, want, rtol=1e-3, atol=2e-5 * float(want.max()))
        self.assertLess(split.nbytes(), .6 * dense.nbytes())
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
