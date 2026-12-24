"""Persistent local-space carrier contract (WL141): identity apart from pose, object-frame partition, weighted charts,
node correspondence and the edge reconstruction of mesh faces (CPU)."""

import math
import unittest

import numpy as np
import torch

from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField
from coflo.transport.readout import assemble_values, node_correspondence

DT = torch.float64
I4 = tuple(np.eye(4).reshape(-1).tolist())


def icosphere(level, radius):
    t = (1 + 5 ** .5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache, G = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            G += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = G
    N = np.array(V)
    return MeshData(N * radius, np.array(F, np.int64), N.copy())


def sheet(n, size):
    """Flat open sheet over [0, size]^2 at z = 0 with face normals (+z is the front)."""
    xs, ys = np.meshgrid(np.linspace(0, size, n + 1), np.linspace(0, size, n + 1), indexing="ij")
    V = np.stack((xs, ys, 0 * xs), -1).reshape(-1, 3)
    idx = lambda i, j: i * (n + 1) + j
    F = [t for i in range(n) for j in range(n)
         for t in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))]
    return MeshData(V, np.array(F))


def cube(half):
    V = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)], np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return MeshData(V, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]))


def rotation(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def pose(R=None, t=(0, 0, 0), scale=1.0):
    m = np.eye(4)
    m[:3, :3] = (np.eye(3) if R is None else R) * scale
    m[:3, 3] = t
    return tuple(m.reshape(-1).tolist())


POSES = (pose(), pose(rotation((1, 2, 3), 0.7), (0.3, -1.2, 2.0)), pose(rotation((0, 1, -1), 2.1), (5, 0, -3)))
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")


def sphere(to_world=I4, size=0.4, **kw):
    return SurfaceCarrier([SurfaceSpec("s", "mesh", to_world, size, icosphere(3, 0.5), **kw)])


class Identity(unittest.TestCase):
    def test_object_frame_partition_does_not_depend_on_the_construction_pose(self):
        built = [sphere(p, **CANDIDATE) for p in POSES]
        for car in built[1:]:
            self.assertEqual(car.identity, built[0].identity)
            a, b = built[0].mesh_chart("s"), car.mesh_chart("s")
            for name in ("keys", "p_cls", "p_axes", "patch_area", "p_amin", "p_amax", "t_ab"):
                self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        self.assertNotEqual(built[0].pose_hash(), built[1].pose_hash())

    def test_a_mesh_defaults_to_the_atlas_in_the_object_frame(self):
        spec = SurfaceSpec("s", "mesh", I4, 0.4, icosphere(3, 0.5))
        self.assertEqual((spec.partition, spec.frame), ("atlas", "object"))
        grid = SurfaceSpec("s", "mesh", I4, 0.4, icosphere(3, 0.5), chart="area")     # an option of the grid selects it
        self.assertEqual((grid.partition, grid.frame, grid.sweep), ("grid", "reference", "class"))
        self.assertEqual(sphere(POSES[0]).identity, sphere(POSES[1]).identity)

    def test_reference_frame_identity_contains_the_construction_pose(self):
        ref = dict(partition="grid", frame="reference")
        a, b = sphere(POSES[0], **ref), sphere(POSES[1], **ref)
        self.assertNotEqual(a.identity, b.identity)
        self.assertEqual(a.identity, sphere(POSES[0], **ref).identity)

    def test_identity_separates_partition_inputs(self):
        base = sphere(**CANDIDATE)
        self.assertNotEqual(base.identity, sphere(size=0.3, **CANDIDATE).identity)
        self.assertNotEqual(base.identity, sphere(chart="linear", frame="object").identity)
        self.assertNotEqual(base.identity, sphere(pose(scale=1.5), **CANDIDATE).identity)

    def test_rigid_edits_change_the_pose_only(self):
        car = sphere(POSES[0], **CANDIDATE)
        identity, start = car.identity, car.pose_hash()
        area = car.patch_area.clone()
        seen = {start}
        for k, p in enumerate(POSES[1:], 1):
            car.set_pose("s", p)
            self.assertEqual(car.identity, identity)
            self.assertEqual(car.pose_revision, k)
            self.assertNotIn(car.pose_hash(), seen)
            seen.add(car.pose_hash())
        car.set_pose("s", POSES[0])
        self.assertEqual(car.pose_hash(), start)
        self.assertTrue(torch.equal(car.patch_area, area))
        m = car.rest_pose("s")
        self.assertLess(float((m[:3, :3].T @ m[:3, :3] - torch.eye(3, dtype=DT)).abs().max()), 1e-10)
        with self.assertRaises(ValueError):
            car.set_pose("s", pose(scale=1.1))

    def test_primitives_have_a_pose_independent_identity(self):
        make = lambda p: SurfaceCarrier([SurfaceSpec("r", "rect", p, 0.5), SurfaceSpec("b", "sphere", p, 0.4)])
        a, b = make(POSES[0]), make(POSES[1])
        self.assertEqual(a.identity, b.identity)
        self.assertNotEqual(a.pose_hash(), b.pose_hash())
        self.assertTrue(a.uniform_measure)
        self.assertIsNone(a.node_mass(5))


class Addresses(unittest.TestCase):
    def test_addresses_follow_rigid_edits_and_return(self):
        car = sphere(POSES[0], **CANDIDATE)
        g = torch.Generator().manual_seed(1)
        n = 4000
        patch = torch.randint(0, car.NP, (n,), generator=g)
        bins = torch.randint(0, car.NB, (n,), generator=g)
        q = torch.rand((n, 4), dtype=DT, generator=g) * 0.98 + 0.01
        surface = torch.zeros(n, dtype=torch.long)
        for p in POSES[1:] + POSES[:1]:
            car.set_pose("s", p)
            x, _, w = car.rays(patch, bins, q)
            pa, ba, qa, cos = car.address(surface, x, w)
            self.assertTrue(torch.equal(pa, patch))
            self.assertTrue(torch.equal(ba, bins))
            self.assertLess(float((qa - q).abs().max()), 1e-7)

    def test_a_carrier_built_at_the_edited_pose_gives_the_same_addresses(self):
        edited = sphere(POSES[0], **CANDIDATE)
        edited.set_pose("s", POSES[2])
        rebuilt = sphere(POSES[2], **CANDIDATE)
        g = torch.Generator().manual_seed(2)
        n = 3000
        patch = torch.randint(0, edited.NP, (n,), generator=g)
        bins = torch.randint(0, edited.NB, (n,), generator=g)
        q = torch.rand((n, 4), dtype=DT, generator=g) * 0.98 + 0.01
        x, _, w = edited.rays(patch, bins, q)
        pa, ba, qa, _ = rebuilt.address(torch.zeros(n, dtype=torch.long), x, w)
        self.assertTrue(torch.equal(pa, patch))
        self.assertTrue(torch.equal(ba, bins))
        self.assertLess(float((qa - q).abs().max()), 1e-7)


class Measure(unittest.TestCase):
    def setUp(self):
        self.car = sphere(**CANDIDATE)

    def test_node_masses_are_the_hat_integrals_of_the_density(self):
        car, size, k = self.car, 5, 4000
        u = (torch.arange(k, dtype=DT) + .5) / k
        hat = (1 - (u[None, :] * (size - 1) - torch.arange(size, dtype=DT)[:, None]).abs()).clamp_min(0)
        mass = car.node_mass(size)
        centre = car.node_centroid(size)
        self.assertLess(float((mass.sum(1) - 1).abs().max()), 1e-12)
        for p in range(0, car.NP, 5):
            q = torch.stack((u, torch.full_like(u, .5), torch.full_like(u, .5), torch.full_like(u, .5)), -1)
            d = car.chart_density(torch.full((k,), p), q)
            self.assertLess(abs(float(d.mean()) - 1), 2e-3)
            self.assertLess(float(((hat * d).mean(1) - mass[p]).abs().max()), 2e-3)
            self.assertLess(float(((hat * d * u).mean(1) / (hat * d).mean(1) - centre[p]).abs().max()), 2e-3)

    def test_area_uniform_draws_follow_the_density(self):
        car = self.car
        g = torch.Generator().manual_seed(3)
        n, size = 200_000, 5
        patch = torch.randint(0, car.NP, (n,), generator=g)
        q = car.uniform_q(patch, torch.rand((n, 4), dtype=DT, generator=g))
        x = q[:, 0] * (size - 1)
        hat = (1 - (x[:, None] - torch.arange(size, dtype=DT)[None]).abs()).clamp_min(0)
        mean = torch.zeros(car.NP, size, dtype=DT).index_add_(0, patch, hat) / torch.bincount(patch, minlength=car.NP)[:, None]
        self.assertLess(float((mean - car.node_mass(size)).abs().max()), 0.03)
        # the points are uniform on the sphere: their mean is its centre
        point, _, _ = car.rays(patch, torch.zeros_like(patch), q)
        self.assertLess(float(point.mean(0).abs().max()), 5e-3)

    def test_a_constant_radiance_reads_as_constant(self):
        car = self.car
        field = FunctionalField(car, 5, 3, dtype=DT)
        v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
        axis = torch.tensor([.25, .5, .25], dtype=DT)
        plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT)
        angular = (axis[:, None] * axis[None, :]).reshape(-1)
        spatial = car.node_mass(5)[:, :, None] * plain[None, None, :]
        v[:] = (car.patch_area[:, None, None, None, None] * car.bin_projected[None, :, None, None, None]
                * spatial[:, None, :, :, None] * angular[None, None, None, None, :])[..., None]
        g = torch.Generator().manual_seed(4)
        n = 5000
        patch = torch.randint(0, car.NP, (n,), generator=g)
        bins = torch.randint(0, car.NB, (n,), generator=g)
        read = field.radiance(patch, bins, torch.rand((n, 4), dtype=DT, generator=g))
        self.assertLess(float((read - 1).abs().max()), 1e-12)
        total = field.values.sum()
        assemble_values(field.values, car, field.lattice.sizes)
        self.assertLess(abs(float(field.values.sum() / total) - 1), 1e-12)
        read = field.radiance(patch, bins, torch.rand((n, 4), dtype=DT, generator=g))
        self.assertLess(float((read - 1).abs().max()), 1e-9)
        assemble_values(field.values, car, field.lattice.sizes, reconstruct=True)
        read = field.radiance(patch, bins, torch.rand((n, 4), dtype=DT, generator=g))
        self.assertLess(float((read - 1).abs().max()), 1e-9)


class Correspondence(unittest.TestCase):
    def groups(self, car, size=5):
        t = node_correspondence(car, size)
        return t, [torch.nonzero(t["group"] == k)[:, 0] for k in range(int(t["group"].max()) + 1)]

    def test_plane_joins_every_shared_node(self):
        car = SurfaceCarrier([SurfaceSpec("p", "mesh", POSES[1], 0.5, sheet(4, 1.0), **CANDIDATE)])
        self.assertEqual(car.NP, 4)
        t, groups = self.groups(car)
        self.assertEqual(sorted(len(g) for g in groups), [2] * 16 + [4])
        # open edges: only the border of the sheet (two lattice edges of every patch)
        for patch, node, inner, gain, loss in t["open"]:
            self.assertEqual(len(patch), 4 * 5)
            self.assertLess(float((gain - 1.5).abs().max()), 1e-9)
            self.assertLess(float((loss - 0.25).abs().max()), 1e-9)

    def test_creases_and_sides_stay_apart(self):
        car = SurfaceCarrier([SurfaceSpec("c", "mesh", I4, 0.5, cube(0.5), **CANDIDATE),
                              SurfaceSpec("p", "mesh", I4, 0.5, sheet(4, 1.0), True, **CANDIDATE)])
        t, groups = self.groups(car)
        chart = car.mesh_chart("c")
        base = car.face_base[1]
        for g in groups:
            patch = t["patch"][g]
            self.assertEqual(len(torch.unique(car.patch_surface[patch])), 1)
            self.assertEqual(len(torch.unique(car.patch_side[patch])), 1)
            if int(patch[0]) < base:
                self.assertEqual(len(torch.unique(chart.p_cls[patch])), 1)
        on_cube = torch.tensor([int(t["patch"][g][0]) < base for g in groups])
        self.assertEqual(int(on_cube.sum()), 6 * 17)
        self.assertEqual(int((~on_cube).sum()), 2 * 17)

    def test_collapsed_chart_edges_are_not_joined(self):
        car = sphere(**CANDIDATE)
        t, groups = self.groups(car)
        for g in groups:
            self.assertEqual(len(torch.unique(t["patch"][g])), len(g))

    def test_correspondence_does_not_depend_on_the_pose(self):
        a = sphere(POSES[0], **CANDIDATE)
        b = sphere(POSES[2], **CANDIDATE)
        ta, tb = node_correspondence(a, 5), node_correspondence(b, 5)
        for key in ("patch", "node", "group"):
            self.assertTrue(torch.equal(ta[key], tb[key]), key)
        self.assertLess(float((ta["measure"] - tb["measure"]).abs().max()), 1e-12)
        for x, y in zip(ta["open"], tb["open"]):
            self.assertTrue(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]))


class Readout(unittest.TestCase):
    def linear_field(self, car, f):
        """Exact hat moments of a field that is linear in the chart of every patch and constant in direction."""
        field = FunctionalField(car, 5, 3, dtype=DT)
        v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
        plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT)
        centre = torch.tensor([1 / 12, .25, .5, .75, 11 / 12], dtype=DT)
        axis = torch.tensor([.25, .5, .25], dtype=DT)
        angular = (axis[:, None] * axis[None, :]).reshape(-1)
        iu, iv = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
        for p in range(car.NP):
            q = torch.stack((centre[iu.reshape(-1)], centre[iv.reshape(-1)], torch.full((25,), .5, dtype=DT),
                             torch.full((25,), .5, dtype=DT)), -1)
            x, _, _ = car.rays(torch.full((25,), p), torch.zeros(25, dtype=torch.long), q)
            value = f(x).view(5, 5) * plain[:, None] * plain[None, :] * car.patch_area[p]
            v[p] = (value[None, :, :, None] * car.bin_projected[:, None, None, None] * angular[None, None, None, :])[..., None]
        return field

    def test_reconstruction_reads_a_linear_field_exactly(self):
        car = SurfaceCarrier([SurfaceSpec("p", "mesh", I4, 0.5, sheet(4, 1.0), **CANDIDATE)])
        f = lambda x: 1 + 0.5 * x[:, 0] - 0.3 * x[:, 1]
        field = self.linear_field(car, f)
        g = torch.Generator().manual_seed(5)
        n = 4000
        patch = torch.randint(0, car.NP, (n,), generator=g)
        bins = torch.randint(0, car.NB, (n,), generator=g)
        q = torch.rand((n, 4), dtype=DT, generator=g)
        x, _, _ = car.rays(patch, bins, q)
        truth = f(x)
        lumped = float((field.radiance(patch, bins, q)[:, 0] - truth).abs().max())
        total = field.values.sum()
        assemble_values(field.values, car, field.lattice.sizes)
        self.assertLess(abs(float(field.values.sum() / total) - 1), 1e-12)
        joined = float((field.radiance(patch, bins, q)[:, 0] - truth).abs().max())
        field = self.linear_field(car, f)
        assemble_values(field.values, car, field.lattice.sizes, reconstruct=True)
        rebuilt = float((field.radiance(patch, bins, q)[:, 0] - truth).abs().max())
        self.assertGreater(lumped, 0.02)
        self.assertGreater(joined, 0.02)          # the border of the sheet keeps its one-sided nodes
        self.assertLess(rebuilt, 1e-9)

    def test_reconstruction_keeps_the_sign(self):
        car = SurfaceCarrier([SurfaceSpec("p", "mesh", I4, 0.5, sheet(4, 1.0), **CANDIDATE)])
        field = self.linear_field(car, lambda x: (x[:, 0] - 0.02).clamp_min(0) * 50)
        assemble_values(field.values, car, field.lattice.sizes, reconstruct=True)
        self.assertGreaterEqual(float(field.values.min()), 0.0)

    def test_primitive_faces_are_not_changed_by_the_mesh_options(self):
        car = SurfaceCarrier([SurfaceSpec("b", "box", I4, 0.5), SurfaceSpec("s", "sphere", pose(scale=0.5), 0.4)])
        g = torch.Generator().manual_seed(6)
        base = torch.rand((car.NP * car.NB * 5 * 5 * 9, 3), dtype=DT, generator=g)
        a = assemble_values(base.clone(), car, (5, 5, 3, 3))
        b = assemble_values(base.clone(), car, (5, 5, 3, 3), reconstruct=True)
        self.assertTrue(torch.equal(a, b))


def islands():
    """Two flat squares in the plane z = 0, apart along both in-plane axes, small enough to share one patch."""
    V, F = [], []
    for x0, y0 in ((0.05, 0.05), (0.55, 0.55)):
        k = len(V)
        V += [(x0, y0, 0), (x0 + 0.1, y0, 0), (x0 + 0.1, y0 + 0.1, 0), (x0, y0 + 0.1, 0)]
        F += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return MeshData(np.array(V, float), np.array(F, np.int64))


class SeparatePieces(unittest.TestCase):
    """A patch that holds separate pieces of surface: the chart has no area between them."""

    def setUp(self):
        self.car = SurfaceCarrier([SurfaceSpec("i", "mesh", POSES[1], 1.0, islands(), **CANDIDATE)])

    def draws(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        patch = torch.randint(0, self.car.NP, (n,), generator=g)
        bins = torch.randint(0, self.car.NB, (n,), generator=g)
        return patch, bins, self.car.uniform_q(patch, torch.rand((n, 4), dtype=DT, generator=g))

    def test_one_patch_holds_both_pieces_and_a_node_without_mass(self):
        car = self.car
        self.assertEqual(car.NP, 1)
        self.assertLess(abs(float(car.patch_area.sum()) - 0.02), 1e-12)
        mass = car.node_mass(5)
        self.assertEqual(float(mass[0, 2]), 0.0)
        self.assertLess(abs(float(mass.sum()) - 1), 1e-12)
        u = torch.tensor([0.5, 0.05], dtype=DT)
        q = torch.stack((u, torch.full_like(u, .5), torch.full_like(u, .5), torch.full_like(u, .5)), -1)
        d = car.chart_density(torch.zeros(2, dtype=torch.long), q)
        self.assertEqual(float(d[0]), 0.0)
        self.assertGreater(float(d[1]), 0.0)

    def test_surface_points_keep_their_address(self):
        car = self.car
        patch, bins, q = self.draws(20_000, 7)
        x, _, w = car.rays(patch, bins, q)
        pa, ba, qa, _ = car.address(car.patch_surface[patch], x, w)
        self.assertTrue(bool(((pa == patch) & (ba == bins)).all()))
        self.assertLess(float((qa - q).abs().max()), 1e-9)

    def test_a_constant_radiance_reads_as_constant_under_every_readout(self):
        car = self.car
        field = FunctionalField(car, 5, 3, dtype=DT)
        v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
        axis = torch.tensor([.25, .5, .25], dtype=DT)
        plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT)
        angular = (axis[:, None] * axis[None, :]).reshape(-1)
        spatial = car.node_mass(5)[:, :, None] * plain[None, None, :]
        v[:] = (car.patch_area[:, None, None, None, None] * car.bin_projected[None, :, None, None, None]
                * spatial[:, None, :, :, None] * angular[None, None, None, None, :])[..., None]
        patch, bins, q = self.draws(5000, 8)
        total = float(field.values.sum())
        for step in (None, False, True):
            if step is not None:
                assemble_values(field.values, car, field.lattice.sizes, reconstruct=step)
            self.assertTrue(bool(torch.isfinite(field.values).all()))
            self.assertLess(abs(float(field.values.sum()) / total - 1), 1e-12)
            read = field.radiance(patch, bins, q)
            self.assertTrue(bool(torch.isfinite(read).all()))
            self.assertLess(float((read - 1).abs().max()), 1e-9)

    def test_deposited_flux_reads_back_finite(self):
        car = self.car
        field = FunctionalField(car, 5, 3, dtype=DT)
        patch, bins, q = self.draws(50_000, 9)
        field.add(patch, bins, q, torch.ones((len(patch), 3), dtype=DT))
        self.assertEqual(float(field.values.view(car.NP, car.NB, 5, 5, 9, 3)[:, :, 2].abs().max()), 0.0)
        for step in (None, False, True):
            if step is not None:
                assemble_values(field.values, car, field.lattice.sizes, reconstruct=step)
            self.assertTrue(bool(torch.isfinite(field.radiance(patch, bins, q)).all()))


if __name__ == "__main__":
    unittest.main()
