"""Per-patch lattice states: fields with lattice classes, lattice transfer, layout rules, block-wise response (CPU)."""

import math
import unittest

import numpy as np
import torch

try:                                    # the training module imports the Mitsuba bridge; nothing here traces a ray
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb" if torch.cuda.is_available() else "llvm_ad_rgb")
    HAVE_MITSUBA = True
except Exception:  # pragma: no cover
    HAVE_MITSUBA = False

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField, PatchLattices
from coflo.transport.layout import StateLayout, angular_error, choose_angular, density_gram, restrict_positive_1d, spatial_nodes, transfer_1d
from coflo.transport.operator import LayoutSpatial, OperatorStore, RotationOperator, SpatialWeights, apply_response, response_block


def scaled(t, s):
    return ((s, 0, 0, t[0]), (0, s, 0, t[1]), (0, 0, s, t[2]), (0, 0, 0, 1))


def carrier():
    specs = [SurfaceSpec("floor", "rect", scaled((0, 0, 0), 1.0), .5),
             SurfaceSpec("box", "box", scaled((0, 0, 1), .3), .3),
             SurfaceSpec("ball", "sphere", scaled((1, 1, .5), .4), .4)]
    return SurfaceCarrier(specs, device="cpu")


def packets(car, n, seed, patches=None):
    gen = torch.Generator().manual_seed(seed)
    pool = torch.arange(car.NP) if patches is None else patches
    patch = pool[torch.randint(0, len(pool), (n,), generator=gen)]
    bins = torch.randint(0, car.NB, (n,), generator=gen)
    q = torch.rand((n, 4), generator=gen, dtype=torch.float64)
    flux = torch.rand((n, 3), generator=gen, dtype=torch.float64)
    return patch, bins, q, flux


class FieldClassTests(unittest.TestCase):
    def test_one_class_equals_the_single_lattice_field(self):
        car = carrier()
        a = FunctionalField(car, 5, 11)
        b = FunctionalField(car, lattices=PatchLattices.uniform(car, 5, 11))
        pk = packets(car, 20000, 1)
        a.add(*pk)
        b.add(*pk)
        self.assertTrue(torch.equal(a.values, b.parts[0].values))
        probe = packets(car, 5000, 2)
        self.assertTrue(torch.equal(a.radiance(*probe[:3]), b.radiance(*probe[:3])))
        da = a.draw(30000, torch.Generator().manual_seed(9))
        db = b.draw(30000, torch.Generator().manual_seed(9))
        for x, y in zip(da, db):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(a.total(), b.total()))

    def test_bare_field_of_some_rows_draws_like_the_full_field(self):
        # the medium operators assemble a field of their boundary rows attribute by attribute (WL139 code path)
        car = carrier()
        full = FunctionalField(car, 7, 7)
        full.add(*packets(car, 20000, 3))
        bare = FunctionalField.__new__(FunctionalField)
        bare.carrier, bare.lattice = car, full.lattice
        bare.values = full.values
        for x, y in zip(full.draw(20000, torch.Generator().manual_seed(4)), bare.draw(20000, torch.Generator().manual_seed(4))):
            self.assertTrue(torch.equal(x, y))
        rows = torch.tensor([1, 4, 5, car.NP - 1])
        some = FunctionalField.__new__(FunctionalField)
        some.carrier, some.lattice = car, full.lattice
        some.values = full.values.view(car.NP, car.NB, full.lattice.per, 3)[rows].reshape(-1, 3)
        patch, bins, q, flux = some.draw(20000, torch.Generator().manual_seed(5))
        self.assertTrue(int(patch.max()) < len(rows))
        kept = full.values.view(car.NP, -1, 3)[rows].sum((0, 1))
        self.assertAlmostEqual(float(flux.sum()) / float(kept.sum()), 1., places=4)      # the RGB sum is carried exactly
        self.assertTrue(torch.allclose(flux.sum(0).to(torch.float64), kept.to(torch.float64), rtol=.01))
        share = torch.bincount(patch, minlength=len(rows)).double() / len(patch)
        want = full.values.view(car.NP, -1, 3)[rows].clamp_min(0).sum((1, 2)).double()
        self.assertTrue(torch.allclose(share, want / want.sum(), atol=.02))

    def test_compact_rows_are_read_in_place_where_they_are_consecutive(self):
        car = carrier()
        full = FunctionalField(car, 7, 7)
        full.add(*packets(car, 20000, 3))
        before = full.values.clone()
        cells = full.values.view(car.NP, -1, 3)
        for rows, shared in ((torch.arange(2, 6), True), (torch.tensor([1, 4, 5, car.NP - 1]), False),
                             (torch.tensor([3, 2]), False), (torch.arange(0), False)):
            some = full.compact(rows)
            self.assertTrue(torch.equal(some.values, cells[rows].reshape(-1, 3)))
            same = some.values.untyped_storage().data_ptr() == full.values.untyped_storage().data_ptr()
            self.assertEqual(same, shared)
            copy = FunctionalField.__new__(FunctionalField)
            copy.carrier, copy.lattice, copy.values = car, full.lattice, cells[rows].reshape(-1, 3).clone()
            for x, y in zip(some.draw(5000, torch.Generator().manual_seed(6)), copy.draw(5000, torch.Generator().manual_seed(6))):
                self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(full.values, before))

    def test_classes_behave_as_their_own_lattices(self):
        car = carrier()
        floor = torch.nonzero(car.patch_surface == 0)[:, 0]
        spatial = torch.full((car.NP,), 2)
        angular = torch.full((car.NP,), 3)
        spatial[floor], angular[floor] = 5, 11
        lat = PatchLattices(car, spatial, angular)
        self.assertEqual(sorted(lat.sizes), [(2, 3), (5, 11)])
        mixed = FunctionalField(car, lattices=lat)
        fine, coarse = FunctionalField(car, 5, 11), FunctionalField(car, 2, 3)
        pk = packets(car, 40000, 3)
        for f in (mixed, fine, coarse):
            f.add(*pk)
        torch.testing.assert_close(mixed.total(), fine.total(), rtol=1e-6, atol=0)
        probe = packets(car, 8000, 4)
        on_floor = car.patch_surface[probe[0]] == 0
        got = mixed.radiance(*probe[:3])
        self.assertTrue(torch.equal(got[on_floor], fine.radiance(*probe[:3])[on_floor]))
        self.assertTrue(torch.equal(got[~on_floor], coarse.radiance(*probe[:3])[~on_floor]))
        self.assertEqual(mixed.nbytes(), lat.nbytes())
        self.assertLess(mixed.nbytes(), fine.nbytes())
        with self.assertRaises(AttributeError):
            mixed.values
        torch.testing.assert_close(mixed.patch_values(floor), fine.values.view(car.NP, car.NB, 25, 121, 3)[floor])

    def test_draw_follows_the_state(self):
        car = carrier()
        spatial = torch.where(car.patch_surface == 0, 5, 2)
        angular = torch.where(car.patch_surface == 2, 7, 2)
        field = FunctionalField(car, lattices=PatchLattices(car, spatial, angular))
        lit = torch.nonzero(car.patch_surface != 1)[:, 0]
        pk = packets(car, 60000, 5, lit)
        field.add(*pk)
        patch, bins, q, flux = field.draw(200000, torch.Generator().manual_seed(6))
        self.assertTrue(bool((car.patch_surface[patch] != 1).all()))
        self.assertTrue(bool(((q >= 0) & (q <= 1)).all()))
        torch.testing.assert_close(flux.sum(0).double(), field.total().double(), rtol=2e-2, atol=0)
        expected = torch.zeros(car.NP, dtype=torch.float64).index_add_(0, pk[0], pk[3].sum(1))
        got = torch.zeros(car.NP, dtype=torch.float64).index_add_(0, patch, flux.sum(1).double())
        self.assertLess(float((got - expected).abs().sum() / expected.sum()), .05)
        again = FunctionalField(car, lattices=field.lattices)
        again.add(patch, bins, q, flux.double())
        probe = packets(car, 4000, 7, lit)
        a, b = field.radiance(*probe[:3]), again.radiance(*probe[:3])
        self.assertLess(float((a - b).abs().mean() / a.abs().mean()), .6)      # same state up to sampling noise

    def test_host_staging(self):
        car = carrier()
        lat = PatchLattices(car, torch.where(car.patch_surface == 0, 5, 2), torch.full((car.NP,), 3))
        field = FunctionalField(car, lattices=lat)
        field.add(*packets(car, 5000, 8))
        copy = field.like([b.clone() for b in field.blocks("cpu")])
        probe = packets(car, 1000, 9)
        self.assertTrue(torch.equal(field.radiance(*probe[:3]), copy.radiance(*probe[:3])))
        before = field.total().clone()
        field.divide_(4)
        torch.testing.assert_close(field.total(), before / 4)


class TransferTests(unittest.TestCase):
    def test_transfer_conserves_flux(self):
        volume = lambda n: np.r_[.5, np.ones(n - 2), .5] / (n - 1)
        for fine, coarse in ((11, 2), (11, 5), (11, 7), (7, 3), (7, 5), (7, 6), (5, 5)):
            r, p = transfer_1d(fine, coarse)
            np.testing.assert_allclose(r.sum(0), 1, atol=1e-12)
            np.testing.assert_allclose(p.sum(0), 1, atol=1e-12)
            np.testing.assert_allclose(r @ volume(fine), volume(coarse), atol=1e-12)      # a constant density is kept
            np.testing.assert_allclose(p @ volume(coarse), volume(fine), atol=1e-12)
            self.assertTrue((p >= -1e-15).all())
            q = restrict_positive_1d(fine, coarse)
            np.testing.assert_allclose(q.sum(0), 1, atol=1e-12)
            np.testing.assert_allclose(q @ volume(fine), volume(coarse), atol=1e-12)
            self.assertTrue((q >= 0).all())
        for fine, coarse in ((11, 2), (11, 3), (7, 3), (7, 4)):                           # refinement: exact, at the nodes
            at_nodes = np.clip(1 - np.abs(np.linspace(0, 1, fine)[None, :] * (coarse - 1) - np.arange(coarse)[:, None]), 0, None)
            np.testing.assert_allclose(transfer_1d(fine, coarse)[0], at_nodes, atol=1e-12)
            np.testing.assert_allclose(restrict_positive_1d(fine, coarse), at_nodes, atol=1e-12)
        np.testing.assert_allclose(transfer_1d(7, 7)[0], np.eye(7), atol=1e-12)

    def test_no_ripple_between_lattices_that_do_not_nest(self):
        """A density without angular structure has no error on any coarser lattice."""
        for fine, coarse in ((11, 7), (11, 5), (7, 5)):
            v = np.r_[.5, np.ones(fine - 2), .5] / (fine - 1)
            flat = torch.tensor(np.outer(v, v).reshape(-1))
            self.assertAlmostEqual(float(flat @ density_gram(fine, coarse) @ flat), 0.0, places=12)

    def test_density_gram(self):
        g = density_gram(5)
        flat = torch.tensor(np.outer(*(2 * [np.r_[.125, .25, .25, .25, .125]])).reshape(-1))     # uniform density 1
        self.assertAlmostEqual(float(flat @ g @ flat), 1.0, places=12)
        self.assertAlmostEqual(float(flat @ density_gram(5, 2) @ flat), 0.0, places=12)          # a constant is kept
        gen = torch.Generator().manual_seed(1)
        rough = torch.rand(25, generator=gen, dtype=torch.float64)
        errors = [float(rough @ density_gram(5, c) @ rough) for c in (2, 3, 5)]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], 1e-6)
        self.assertAlmostEqual(errors[2], 0.0, places=12)

    def test_spatial_nodes(self):
        area = torch.tensor([.0625, .03, .0625 / 16, 1e-6, .25])
        self.assertEqual(spatial_nodes(area, .0625, 2, 5).tolist(), [5, 4, 2, 2, 5])
        self.assertEqual(spatial_nodes(area, .25 / 6, 2, 7).tolist(), [7, 6, 3, 2, 7])


class ResponseBlockTests(unittest.TestCase):
    """Block-wise response application: the dense case is reproduced exactly; mixed lattices follow their operators."""

    def setUp(self):
        self.car = carrier()
        car = self.car

        def group_scale(patch, q):
            group = car.patch_surface[patch].clone()
            scale = torch.stack((.2 + .6 * q[:, 0], .5 + 0 * q[:, 0], .9 - .5 * q[:, 1]), 1)
            return group, scale

        self.group_scale = group_scale

    def operator(self, a_in, a_out, seed, kind):
        """A smooth lobe (kind 'gloss') or an angle-independent response (kind 'diffuse') as a dense K."""
        car, gen = self.car, torch.Generator().manual_seed(seed)
        n_in, n_out = car.NB * a_in * a_in, car.NB * a_out * a_out
        if kind == "diffuse":
            out = torch.rand(n_out, generator=gen, dtype=torch.float64)
            return (out / out.sum())[None, :, None].expand(3, n_out, n_in).float().contiguous()
        return torch.rand((3, n_out, n_in), generator=gen, dtype=torch.float64).float() / n_out

    def test_dense_layout_is_reproduced(self):
        car = self.car
        ops = {g: self.operator(7, 11, 10 + g, "gloss") for g in range(3)}
        spatial = SpatialWeights(car, 7, 5, self.group_scale, per_node=8, seed=3)
        incident = FunctionalField(car, 7, 7)
        incident.add(*packets(car, 30000, 11))
        reference = apply_response(incident, ops, spatial)
        layout = StateLayout(car, PatchLattices.uniform(car, 7, 7), PatchLattices.uniform(car, 5, 11))
        mixed_in = layout.incident_field()
        mixed_in.add(*packets(car, 30000, 11))
        out = apply_response(mixed_in, ops, LayoutSpatial(layout, self.group_scale, per_node=8, seed=3), layout=layout)
        torch.testing.assert_close(out.parts[0].values, reference.values, rtol=1e-6, atol=1e-9)

    def test_mixed_lattices(self):
        car = self.car
        floor = torch.nonzero(car.patch_surface == 0)[:, 0]
        rest = torch.nonzero(car.patch_surface != 0)[:, 0]
        layout = StateLayout.from_groups(car, [(0, floor), (1, torch.nonzero(car.patch_surface == 1)[:, 0]),
                                               (2, torch.nonzero(car.patch_surface == 2)[:, 0])],
                                         {0: (7, 11), 1: (2, 2), 2: (2, 3)}, patch_size=.5)
        info = layout.describe()
        self.assertLess(info["outgoing_bytes"], info["dense_outgoing_bytes"])
        ops = {(0, 7, 11): self.operator(7, 11, 1, "gloss"), (1, 2, 2): self.operator(2, 2, 2, "diffuse"),
               (2, 2, 3): self.operator(2, 3, 3, "diffuse")}
        spatial = LayoutSpatial(layout, self.group_scale, per_node=8, seed=5)
        incident = layout.incident_field()
        pk = packets(car, 50000, 12)
        incident.add(*pk)
        out = apply_response(incident, ops, spatial, layout=layout)
        # the floor block equals the dense computation with the same spatial weights
        dense_in = FunctionalField(car, 7, 7)
        on_floor = car.patch_surface[pk[0]] == 0
        dense_in.add(pk[0][on_floor], pk[1][on_floor], pk[2][on_floor], pk[3][on_floor])
        part = next(p for p in spatial.parts if (p.s_in, p.s_out) == (7, 5))

        class Dense:
            s_in, s_out, groups = 7, 5, {0: part.groups[0]}

        dense = apply_response(dense_in, {0: ops[(0, 7, 11)]}, Dense())
        torch.testing.assert_close(out.patch_values(floor), dense.values.view(car.NP, car.NB, 25, 121, 3)[floor], rtol=1e-5, atol=1e-9)
        # an angle-independent response keeps the flux of each patch times its scale
        self.assertGreater(float(out.total().sum()), 0)
        with self.assertRaises(KeyError):
            apply_response(incident, {(0, 7, 11): ops[(0, 7, 11)]}, spatial, layout=layout)

    def test_rotation_operators_on_mixed_lattices(self):
        """An operator stored by azimuth offset gives what its dense form gives, forward and in the block used in training."""
        car = self.car
        layout = StateLayout.from_groups(car, [(g, torch.nonzero(car.patch_surface == g)[:, 0]) for g in range(3)],
                                         {0: (3, 3), 1: (2, 2), 2: (2, 3)}, patch_size=.5)
        fast = {(g, i, o): RotationOperator(self.operator(i, o, g, "gloss"), car.nz, car.nphi) for g, i, o in ((0, 3, 3), (1, 2, 2), (2, 2, 3))}
        dense = {k: K.dense() for k, K in fast.items()}
        spatial = LayoutSpatial(layout, self.group_scale, per_node=16, seed=5, stratified=True)
        incident = layout.incident_field()
        incident.add(*packets(car, 50000, 12))
        a, b = (apply_response(incident, ops, spatial, layout=layout) for ops in (dense, fast))
        for p, q in zip(a.parts, b.parts):
            torch.testing.assert_close(q.values, p.values, rtol=1e-4, atol=1e-4 * float(p.values.abs().max()))
        ball = torch.nonzero(car.patch_surface == 2)[:, 0]
        s = next(i for i, _, members in layout.spatial_classes() if bool(torch.isin(ball[0], members)))
        same = torch.cat([m for i, _, m in layout.spatial_classes() if i == s])
        ball = ball[torch.isin(ball, same)][:4]
        x = torch.rand(len(ball), car.NB, s * s, 4, 3, dtype=torch.float32)
        torch.testing.assert_close(response_block(x, ball, fast, spatial, 3), response_block(x, ball, dense, spatial, 3), rtol=1e-4, atol=1e-6)


class AngularRuleTests(unittest.TestCase):
    def test_bandwidth_of_synthetic_responses(self):
        car = carrier()
        a_in, a_out = 5, 7
        NB = car.NB
        gen = torch.Generator().manual_seed(4)
        vol = lambda a: torch.tensor(np.outer(*(2 * [np.r_[.5, np.ones(a - 2), .5] / (a - 1)])).reshape(-1))
        m_out = (car.bin_projected[:, None] * vol(a_out)[None, :]).reshape(-1)
        # angle-independent response: uniform outgoing radiance, whatever arrives
        diffuse = (m_out / m_out.sum())[None, :, None].expand(3, NB * a_out ** 2, NB * a_in ** 2).float()
        noise = lambda k: k * (1 + .3 * torch.randn(k.shape, generator=gen))
        (n_in, n_out), table = choose_angular(car, noise(diffuse), noise(diffuse), a_in, a_out, .02, (2, 3, 5), (2, 3, 5, 7))
        self.assertEqual((n_in, n_out), (2, 2), table)
        # a response that copies each incident node to one outgoing node keeps all detail
        sharp = torch.zeros(3, NB * a_out ** 2, NB * a_in ** 2)
        cols = torch.arange(NB * a_in ** 2)
        sharp[:, torch.randint(0, NB * a_out ** 2, (len(cols),), generator=gen), cols] = 1.
        (n_in, n_out), table = choose_angular(car, sharp, sharp, a_in, a_out, .02, (2, 3, 5), (2, 3, 5, 7))
        self.assertEqual((n_in, n_out), (5, 7), table)
        e_out, _, _ = angular_error(car, sharp, sharp, a_in, a_out, "out", 2)
        self.assertGreater(e_out, .3)


class HostResidentTests(unittest.TestCase):
    """States kept in host memory (storage='host'): the values of the device states, built window by window."""

    def lattices(self, car):
        return PatchLattices(car, torch.where(car.patch_surface == 0, 5, 2), torch.where(car.patch_surface == 2, 7, 2))

    def test_encoding_and_reading(self):
        car = carrier()
        for make in (lambda **kw: FunctionalField(car, lattices=self.lattices(car), **kw), lambda **kw: FunctionalField(car, 5, 11, **kw)):
            device, host = make(), make(storage="host")
            self.assertTrue(host.streamed and not device.streamed)
            host.window, host.pending_limit = 1 << 16, 1 << 20          # many windows, several flushes
            for seed in (1, 2, 3):
                pk = packets(car, 20000, seed)
                device.add(*pk)
                host.add(*pk)
            device.divide_(3)
            host.divide_(3)
            for x, y in zip(device.parts, host.parts):
                torch.testing.assert_close(y.values, x.values, rtol=1e-4, atol=1e-6)
            probe = packets(car, 4000, 4)
            torch.testing.assert_close(host.radiance(*probe[:3]), device.radiance(*probe[:3]), rtol=1e-3, atol=1e-4)
            torch.testing.assert_close(host.total(), device.total(), rtol=1e-5, atol=0)
            floor = torch.nonzero(car.patch_surface == 0)[:, 0]
            torch.testing.assert_close(host.patch_values(floor), device.patch_values(floor), rtol=1e-4, atol=1e-6)
            self.assertTrue(host.clone_empty().streamed and host.like(host.blocks()).streamed)

    def test_stream_follows_the_state(self):
        car = carrier()
        lit = torch.nonzero(car.patch_surface != 1)[:, 0]
        pk = packets(car, 60000, 5, lit)
        for storage in (None, "host"):
            field = FunctionalField(car, lattices=self.lattices(car), storage=storage)
            field.window = 1 << 16
            field.add(*pk)
            field.flush()
            batches = list(field.stream(200000, torch.Generator().manual_seed(6), batch=1 << 14))
            self.assertGreater(len(batches), 3)
            patch, bins, q, flux = (torch.cat([b[i] for b in batches]) for i in range(4))
            self.assertEqual(len(patch), 200000)
            self.assertTrue(bool((car.patch_surface[patch] != 1).all()))
            self.assertTrue(bool(((q >= 0) & (q <= 1)).all()))
            torch.testing.assert_close(flux.sum(0).double(), field.total().double(), rtol=2e-2, atol=0)
            expected = torch.zeros(car.NP, dtype=torch.float64).index_add_(0, pk[0], pk[3].sum(1))
            got = torch.zeros(car.NP, dtype=torch.float64).index_add_(0, patch, flux.sum(1).double())
            self.assertLess(float((got - expected).abs().sum() / expected.sum()), .05)
            again = FunctionalField(car, lattices=field.lattices)
            again.add(patch, bins, q, flux.double())
            probe = packets(car, 4000, 7, lit)
            x, y = field.radiance(*probe[:3]), again.radiance(*probe[:3])
            self.assertLess(float((x - y).abs().mean() / x.abs().mean()), .6)      # same state up to sampling noise
        self.assertEqual(len(field.draw(5000, torch.Generator().manual_seed(1))[0]), 5000)
        one = FunctionalField(car, 2, 2, storage="host")                             # all draws from one cell
        one.add(torch.zeros(10, dtype=torch.long), torch.zeros(10, dtype=torch.long), torch.rand((10, 4), dtype=torch.float64),
                torch.ones((10, 3), dtype=torch.float64))
        got = list(one.stream(10000, torch.Generator().manual_seed(2), batch=1 << 10))
        self.assertEqual(sum(len(g[0]) for g in got), 10000)
        self.assertLessEqual(max(len(g[0]) for g in got), 1 << 10)
        self.assertEqual(list(FunctionalField(car, 2, 2, storage="host").stream(100, torch.Generator().manual_seed(3))), [])

    def test_response_on_host_states(self):
        car = self.car = carrier()

        def group_scale(patch, q):
            return car.patch_surface[patch].clone(), torch.stack((.2 + .6 * q[:, 0], .5 + 0 * q[:, 0], .9 - .5 * q[:, 1]), 1)

        groups = [(g, torch.nonzero(car.patch_surface == g)[:, 0]) for g in range(3)]
        layout = StateLayout.from_groups(car, groups, {0: (7, 11), 1: (2, 2), 2: (2, 3)}, patch_size=.5)
        operator = lambda *a: ResponseBlockTests.operator(self, *a)
        ops = {(0, 7, 11): operator(7, 11, 1, "gloss"), (1, 2, 2): operator(2, 2, 2, "diffuse"), (2, 2, 3): operator(2, 3, 3, "diffuse")}
        spatial = LayoutSpatial(layout, group_scale, per_node=8, seed=5)
        pk = packets(car, 50000, 12)
        incident = layout.incident_field()
        incident.add(*pk)
        reference = apply_response(incident, ops, spatial, layout=layout)
        for host_layout in (StateLayout(car, layout.incident, layout.outgoing, layout.rule, storage="host"),):
            h_in = host_layout.incident_field()
            h_in.add(*pk)
            h_in.flush()
            out = apply_response(h_in, ops, spatial, layout=host_layout)
            self.assertTrue(out.streamed and out.parts[0].values.device.type == "cpu")
            for x, y in zip(reference.parts, out.parts):
                torch.testing.assert_close(y.values, x.values, rtol=1e-4, atol=1e-7)
        store = OperatorStore(ops, budget=ops[(0, 7, 11)].numel() * 4)       # room for the largest operator only
        staged = apply_response(incident, store, spatial, layout=layout)
        for x, y in zip(reference.parts, staged.parts):
            self.assertTrue(torch.equal(x.values, y.values))
        self.assertIs(store.stage((1, 2, 2), "cpu"), store.stage((1, 2, 2), "cpu"))
        store.stage((0, 7, 11), "cpu")
        self.assertEqual(list(store._staged), [(0, 7, 11)])


@unittest.skipUnless(HAVE_MITSUBA, "Mitsuba is required by the training module")
class GeneratorLayoutTests(unittest.TestCase):
    """The Global generator on state layouts: one lattice equals the dense generator, mixed lattices keep the flux."""

    def setUp(self):
        from coflo.transport.generator import GlobalGenerator, PatchGeometry
        torch.manual_seed(3)
        self.car = car = carrier()
        gen = torch.Generator().manual_seed(2)
        F = torch.rand((car.NP, car.NP), generator=gen)
        F = F / F.sum(1, keepdim=True)
        feats = torch.rand((car.NP, 16), generator=gen)
        self.geo = PatchGeometry(car, F, torch.rand(car.NP, generator=gen), feats, ((0., 0., .5), 2.))
        self.model = GlobalGenerator(token=32, K=4, RHO=6, R_out=4, bin_embed=5).eval()
        self.model.scale_ready.fill_(True)

        def group_scale(patch, q):
            return car.patch_surface[patch].clone(), torch.full((len(patch), 3), .7, dtype=torch.float64)

        self.group_scale = group_scale

    def test_modes_on_other_lattices_keep_their_mass(self):
        for lattice in ((7, 7), (2, 2), (5, 3), (4, 7), (7, 2)):
            modes = self.model.modes(lattice)
            self.assertEqual(modes.shape[1], lattice[0] ** 2 * lattice[1] ** 2)
            torch.testing.assert_close(modes.sum(1), torch.ones(4), rtol=1e-5, atol=0)
            self.assertTrue(bool((modes >= 0).all()))

    def test_one_lattice_equals_the_dense_generator(self):
        from coflo.training.global_training import global_incident
        car = self.car
        dense = FunctionalField(car, 7, 7)
        mixed = FunctionalField(car, lattices=PatchLattices.uniform(car, 7, 7))
        pk = packets(car, 30000, 21)
        dense.add(*pk)
        mixed.add(*pk)
        a = global_incident(self.model, self.geo, dense)
        b = global_incident(self.model, self.geo, mixed)
        torch.testing.assert_close(b.parts[0].values, a.values, rtol=1e-5, atol=1e-12)
        host = FunctionalField(car, lattices=PatchLattices.uniform(car, 7, 7), storage="host")
        host.add(*pk)
        host.flush()
        c = global_incident(self.model, self.geo, host)
        self.assertTrue(c.streamed)
        torch.testing.assert_close(c.parts[0].values, a.values, rtol=1e-4, atol=1e-9)

    def test_mixed_lattices(self):
        from coflo.training import global_training as GT
        car = self.car
        groups = [(g, torch.nonzero(car.patch_surface == g)[:, 0]) for g in range(3)]
        layout = StateLayout.from_groups(car, groups, {0: (7, 11), 1: (2, 2), 2: (3, 5)}, patch_size=.5)
        source = layout.incident_field()
        pk = packets(car, 40000, 22)
        source.add(*pk)
        dense = FunctionalField(car, 7, 7)
        dense.add(*pk)
        # the source's bin moments do not depend on the lattice that holds it (flux exactly, first moments closely)
        m_dense, m_mixed = self.model.field_moments(dense), self.model.field_moments(source)
        torch.testing.assert_close(m_mixed[..., 0, :], m_dense[..., 0, :], rtol=1e-4, atol=1e-7)
        e_dense = GT.global_incident(self.model, self.geo, dense)
        e_mixed = GT.global_incident(self.model, self.geo, source)
        per_patch = lambda f, rows: torch.stack([f.patch_values(r[None]).sum(dim=(0, 1, 2, 3)) for r in rows])
        floor = groups[0][1]
        torch.testing.assert_close(per_patch(e_mixed, floor), per_patch(e_dense, floor), rtol=2e-2, atol=1e-7)
        # training pieces: block prediction, loss and gradient, scale initialisation, evaluation
        ops = {}
        ident = lambda a_in, a_out: torch.rand((3, car.NB * a_out ** 2, car.NB * a_in ** 2)) / (car.NB * a_out ** 2)
        spatial = LayoutSpatial(layout, self.group_scale, per_node=4, seed=1)
        z = layout.sizes()
        for g, patches, W, s_in, s_out in spatial.blocks:
            for a_in, a_out in torch.unique(z[patches][:, [1, 3]], dim=0).tolist():
                ops.setdefault((g, a_in, a_out), ident(a_in, a_out))
        target = layout.outgoing_field()
        target.add(*packets(car, 40000, 23))
        total = torch.zeros(car.NP, 3, dtype=torch.float64)
        blocks = []
        for part in target.parts:
            v = part.values.view(part.count, car.NB, part.lattice.per, 3)
            total[part.patches] = v.sum(dim=(1, 2)).double()
            blocks.append(v.to(torch.float16))
        den = ((total + .05 * total.mean(0, keepdim=True)) / (layout.outgoing.per() * car.NB)[:, None]).float()
        record = GT.Record(dict(geometry=self.geo.to_dict(), layout=layout, spatial=spatial, moments=m_mixed, target=blocks,
                                den=den, info={}), device="cpu")
        model = self.model.train()
        model.scale_ready.fill_(False)
        GT.initialise_scale(model, record, ops)
        report = GT.evaluate(model, record, ops)
        for ratio in report["flux_ratio"]:
            self.assertAlmostEqual(ratio, 1.0, delta=.35)
        patches = torch.randperm(car.NP, generator=torch.Generator().manual_seed(4))[:24]
        loss = GT.chunk_loss(model, record, ops, patches)
        loss.backward()
        loss = loss.detach()
        self.assertTrue(math.isfinite(float(loss)) and float(loss) > 0)
        self.assertGreater(float(model.node_modes.grad.abs().sum()), 0)
        # the choice of normaliser: Eq. 20 as before, or the prediction's own mean, or both
        self.assertRaises(ValueError, GT.chunk_loss, model, record, ops, patches, kind="prediction")
        base = (.05 * total.mean(0, keepdim=True) / (layout.outgoing.per() * car.NB)[:, None]).float()
        held = GT.Record(dict(geometry=self.geo.to_dict(), layout=layout, spatial=spatial, moments=m_mixed, target=blocks,
                              den=den, base=base, info={}), device="cpu")
        self.assertEqual(float(GT.chunk_loss(model, held, ops, patches)), float(loss))
        with torch.no_grad():
            for kind in ("prediction", "symmetric"):
                want = 0.
                for rows, pred, k, local in GT.predict_blocks(model, held, ops, patches):
                    at = patches[rows]
                    x, y = pred.mean(dim=(1, 2)) + base[at], den[at]
                    d = x if kind == "prediction" else (x * (x + y) / 2).sqrt()
                    want += float((((pred - held.block_rows(k, local)) / d[:, None, None, :]) ** 2).mean(dim=(1, 2, 3)).sum()) / len(patches)
                self.assertAlmostEqual(float(GT.chunk_loss(model, held, ops, patches, kind=kind)) / want, 1., places=5)
                whole = float(GT.chunk_loss(model, held, ops, torch.arange(car.NP), kind=kind))
                self.assertAlmostEqual(GT.evaluate(model, held, ops, normaliser=kind)["loss"] / whole, 1., places=5)


if __name__ == "__main__":
    unittest.main()
