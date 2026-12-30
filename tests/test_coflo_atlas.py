"""Atlas partition of mesh surfaces (coflo.geometry.atlas): UV regimes, measure, addressing, ownership and rigid edits (CPU)."""

import math
import unittest

import numpy as np
import torch

from coflo.geometry.atlas import AtlasChart, AtlasOptions, KINDS, REASONS, _average_over_surface, build_atlas, components, topology
from coflo.geometry.lines import carry, split_triangles, surface_average
from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField
from coflo.transport.readout import assemble_values, node_correspondence

DT = torch.float64
IDENTITY = tuple(np.eye(4).reshape(-1).tolist())


def pose(angle, t, axis=(1.0, 2.0, 3.0)):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
    m[:3, 3] = t
    return m


def sheet(n, size, height=None, uv="authored"):
    """Sheet over [0, size]^2; height = (f, (fx, fy)) gives a smooth surface with exact vertex normals."""
    xs, ys = np.meshgrid(np.linspace(0, size, n + 1), np.linspace(0, size, n + 1), indexing="ij")
    z = 0 * xs if height is None else height[0](xs, ys)
    V = np.stack((xs, ys, z), -1).reshape(-1, 3)
    idx = lambda i, j: i * (n + 1) + j
    F = np.array([t for i in range(n) for j in range(n)
                  for t in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))], np.int64)
    N = None
    if height is not None:
        gx, gy = height[1](xs, ys)
        N = np.stack((-gx, -gy, np.ones_like(gx)), -1).reshape(-1, 3)
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
    x, y = V[:, 0] / size, V[:, 1] / size
    UV = dict(authored=np.stack((x, y), 1), tiled=np.stack((4 * x, 1.5 * y + 3), 1), repeated=np.stack((4 * x - 7, 4 * y + 3), 1),
              constant=np.full((len(V), 2), .5),
              squeezed=np.stack((np.where(x <= .75, x, .75 + (x - .75) / 12), y), 1), none=None)[uv]
    return V, F, N, UV


WAVE = (lambda x, y: 0.15 * np.sin(2.3 * x) * np.cos(1.7 * y),
        lambda x, y: (0.15 * 2.3 * np.cos(2.3 * x) * np.cos(1.7 * y), -0.15 * 1.7 * np.sin(2.3 * x) * np.sin(1.7 * y)))


def lat_long_sphere(radius, n_lat, n_lon):
    V, UV, F = [], [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            V.append((radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)))
            UV.append((j / n_lon, 1 - i / n_lat))
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * (n_lon + 1) + j, i * (n_lon + 1) + j + 1
            c, d = a + n_lon + 1, b + n_lon + 1
            if i > 0:
                F.append((a, b, c))
            if i < n_lat - 1:
                F.append((b, d, c))
    V, F = np.array(V), np.array(F, np.int64)
    tri = V[F]
    flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri.mean(1)).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F, V / radius, np.array(UV)


def stacked(n, size):
    """Two halves of a flat sheet unwrapped onto the same UV square, the second mirrored."""
    V, F, _, _ = sheet(n, size)
    right = V[F].mean(1)[:, 0] > size / 2
    ua = np.stack((2 * V[:, 0] / size, V[:, 1] / size), 1)
    ub = np.stack((2 - 2 * V[:, 0] / size, V[:, 1] / size), 1)
    return np.concatenate((V, V)), np.concatenate((F[~right], F[right] + len(V))), None, np.concatenate((ua, ub))


def quilt(n, size, block):
    """Smooth sheet whose unwrap is one small island per block of quads, every island on the same UV square."""
    V0, F0, N0, _ = sheet(n, size, WAVE)
    V, N, UV, F = [], [], [], []
    for t in F0:
        cell = np.floor(V0[t].mean(0)[:2] / size * n / block)
        for k in t:
            V.append(V0[k]), N.append(N0[k])
            UV.append(V0[k][:2] / size * n / block - cell)
        F.append((len(V) - 3, len(V) - 2, len(V) - 1))
    return np.array(V), np.array(F, np.int64), np.array(N), np.array(UV)


def rounded_box(half, radius, n):
    half = np.asarray(half, float)
    g = np.linspace(-1, 1, n + 1)
    V, N, F = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            base = len(V)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[axis], p[a], p[b] = sign, g[i], g[j]
                    q = p * half
                    inner = np.clip(q, -(half - radius), half - radius)
                    d = (q - inner) / max(np.linalg.norm(q - inner), 1e-300)
                    V.append(inner + radius * d), N.append(d)
            idx = lambda i, j: base + i * (n + 1) + j
            for i in range(n):
                for j in range(n):
                    quad = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
                    quad = quad if sign > 0 else quad[::-1]
                    F += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
    return np.array(V), np.array(F, np.int64), np.array(N), None


def cube(half):
    V = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)], np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return V, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int64), None, None


def carrier(mesh, size, m=None, two_sided=False, options=None):
    m = np.eye(4) if m is None else m
    return SurfaceCarrier([SurfaceSpec("s", "mesh", tuple(m.reshape(-1).tolist()), size, MeshData(*mesh), two_sided,
                                       partition="atlas", frame="object", atlas=options)], device="cpu")


def area_shares(car):
    rep = car.mesh_chart("s").report
    total = rep["mesh_area"]
    return ({k: v / total for k, v in rep["area_by_kind"].items()}, {k: v / total for k, v in rep["area_by_reason"].items()}, rep)


def draws(car, n, seed):
    g = torch.Generator().manual_seed(seed)
    patch = torch.randint(0, car.NP, (n,), generator=g)
    bins = torch.randint(0, car.NB, (n,), generator=g)
    q = car.uniform_q(patch, torch.rand((n, 4), dtype=DT, generator=g) * 0.98 + 0.01)
    return patch, bins, q


def pieces_per_patch(car):
    """Connected pieces of surface in every patch (triangles of a patch that share a welded vertex are connected)."""
    chart = car.mesh_chart("s")
    V = np.asarray(car.specs[0].mesh.vertices, float).reshape(-1, 3)
    F = np.asarray(car.specs[0].mesh.faces).reshape(-1, 3)
    weld = np.unique(np.round(V / 1e-9).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    pairs = np.unique(np.stack((chart.t_patch.numpy(), chart.t_parent.numpy()), 1), axis=0)
    n = len(pairs)
    corner = np.unique(np.stack((np.repeat(pairs[:, 0], 3), weld[F[pairs[:, 1]]].reshape(-1)), 1), axis=0, return_inverse=True)[1].reshape(-1)
    label = components(n + int(corner.max()) + 1, np.repeat(np.arange(n), 3), n + corner)
    per = np.unique(np.stack((pairs[:, 0], label[:n]), 1), axis=0)
    return np.bincount(per[:, 0], minlength=chart.G)


class Regimes(unittest.TestCase):
    def test_authored_unwrap_is_kept(self):
        for uv in ("authored", "tiled"):
            kinds, reasons, rep = area_shares(carrier(sheet(24, 1.5, WAVE, uv), 0.25))
            self.assertAlmostEqual(kinds["uv"], 1.0, places=9)
            self.assertAlmostEqual(reasons["kept"], 1.0, places=9)
            self.assertEqual(rep["packed_charts"], 0)

    def test_scale_and_offset_of_the_unwrap_do_not_matter(self):
        a, b = carrier(sheet(24, 1.5, WAVE, "authored"), 0.25), carrier(sheet(24, 1.5, WAVE, "repeated"), 0.25)
        self.assertEqual(a.NP, b.NP)
        self.assertTrue(torch.allclose(a.patch_area, b.patch_area, rtol=1e-9))
        c = carrier(sheet(24, 1.5, WAVE, "tiled"), 0.25)                 # other scales on the two axes: the same grid
        self.assertEqual(a.NP, c.NP)

    def test_constant_and_missing_unwrap_fall_back_to_geometry(self):
        kinds, reasons, _ = area_shares(carrier(sheet(24, 1.5, WAVE, "constant"), 0.25))
        self.assertAlmostEqual(kinds["geometry"], 1.0, places=9)
        self.assertAlmostEqual(reasons["degenerate"], 1.0, places=9)
        kinds, reasons, _ = area_shares(carrier(sheet(24, 1.5, WAVE, "none"), 0.25))
        self.assertAlmostEqual(kinds["geometry"], 1.0, places=9)
        self.assertAlmostEqual(reasons["no_uv"], 1.0, places=9)
        kinds, reasons, _ = area_shares(carrier(sheet(24, 1.5, WAVE, "authored"), 0.25, options=AtlasOptions(use_uv=False)))
        self.assertAlmostEqual(reasons["unused"], 1.0, places=9)

    def test_poles_of_a_latitude_longitude_unwrap_are_left_out(self):
        car = carrier(lat_long_sphere(0.5, 48, 96), 0.25)
        kinds, reasons, rep = area_shares(car)
        self.assertGreater(kinds["uv_part"], 0.9)
        self.assertGreater(kinds["geometry"], 0.01)
        self.assertGreater(reasons["anisotropy"], 0.01)
        chart = car.mesh_chart("s")
        # no triangle that touches a pole is on a chart that keeps the unwrap
        V = np.asarray(car.specs[0].mesh.vertices).reshape(-1, 3)
        F = np.asarray(car.specs[0].mesh.faces).reshape(-1, 3)
        at_pole = (np.abs(V[F][..., 1]) > 0.5 - 1e-9).any(1)
        self.assertTrue(bool((chart.tri_kind[torch.as_tensor(at_pole)] == KINDS.index("geometry")).all()))

    def test_squeezed_part_is_a_chart_of_its_own(self):
        car = carrier(sheet(48, 1.5, WAVE, "squeezed"), 0.25)
        kinds, reasons, rep = area_shares(car)
        self.assertAlmostEqual(kinds["uv_part"], 1.0, places=9)         # all of the unwrap is used, as two scales
        self.assertAlmostEqual(reasons["kept"], 1.0, places=9)

    def test_stacked_islands_do_not_share_addresses(self):
        car = carrier(stacked(8, 1.0), 0.25)
        self.assertAlmostEqual(area_shares(car)[0]["uv"], 1.0, places=9)
        g = torch.Generator().manual_seed(5)
        x = torch.rand((4000, 2), dtype=DT, generator=g) * torch.tensor([0.48, 0.98], dtype=DT) + 0.01
        left = torch.cat((x, torch.zeros(4000, 1, dtype=DT)), 1)
        right = left.clone()
        right[:, 0] = 1.0 - left[:, 0]                                  # the point with the same UV on the other island
        srf = torch.zeros(4000, dtype=torch.long)
        self.assertFalse(bool((car.locate(srf, left)[0] == car.locate(srf, right)[0]).any()))

    def test_small_islands_on_a_smooth_surface_are_not_kept(self):
        car = carrier(quilt(24, 1.5, 2), 0.25)
        kinds, reasons, rep = area_shares(car)
        self.assertAlmostEqual(reasons["fragment"], 1.0, places=9)
        self.assertEqual(rep["packed_charts"], 0)
        self.assertEqual(int(pieces_per_patch(car).max()), 1)
        self.assertLess(car.NP, 80)                                     # 36 nominal patches of area, not one per island


def cases():
    return {"sheet": (sheet(24, 1.5, WAVE), 0.25), "sphere": (lat_long_sphere(0.5, 48, 96), 0.25),
            "box": (rounded_box((0.6, 0.35, 0.4), 0.08, 24), 0.25), "cube": (cube(0.35), 0.35),
            "quilt": (quilt(24, 1.5, 2), 0.25)}


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cases = cases()

    def test_areas_sum_to_the_mesh(self):
        for name, (mesh, size) in self.cases.items():
            car = carrier(mesh, size)
            V, F = mesh[0], mesh[1]
            area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
            self.assertAlmostEqual(float(car.patch_area.sum()) / area, 1.0, places=9, msg=name)
            mass = car.node_mass(5)
            self.assertLess(float((mass.sum(1) - 1).abs().max()), 1e-12, msg=name)

    def test_every_patch_is_one_piece(self):
        for name, (mesh, size) in self.cases.items():
            car = carrier(mesh, size)
            chart = car.mesh_chart("s")
            pieces = pieces_per_patch(car)
            packed = (chart.p_kind == KINDS.index("packed")).numpy()
            self.assertTrue(bool((pieces[~packed] == 1).all()), msg=name)

    def test_no_patch_mixes_flat_and_curved_zones(self):
        car = carrier(*self.cases["box"])
        chart = car.mesh_chart("s")
        curved = chart.tri_curved[chart.t_tri].long()
        lo = torch.full((chart.G,), 2).scatter_reduce(0, chart.t_patch, curved, "amin")
        hi = torch.full((chart.G,), -1).scatter_reduce(0, chart.t_patch, curved, "amax")
        self.assertTrue(bool((lo == hi).all()))
        self.assertGreater(int(chart.tri_curved.sum()), 0)
        self.assertGreater(int((~chart.tri_curved).sum()), 0)

    def test_area_uniform_draws(self):
        mesh, size = self.cases["box"]
        car = carrier(mesh, size)
        chart = car.mesh_chart("s")
        n = 400_000
        g = torch.Generator().manual_seed(9)
        patch = torch.multinomial(car.patch_area / car.patch_area.sum(), n, replacement=True, generator=g)
        q = car.uniform_q(patch, torch.rand((n, 4), dtype=DT, generator=g))
        tri = chart.parent(patch, q[:, 0], q[:, 1])
        V, F = mesh[0], mesh[1]
        area = torch.as_tensor(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1))
        expect = n * area / area.sum()
        use = expect >= 5
        chi = float((((torch.bincount(tri, minlength=len(area)).double() - expect) ** 2 / expect)[use]).sum()) / (int(use.sum()) - 1)
        self.assertLess(abs(chi - 1), 4 * math.sqrt(2 / (int(use.sum()) - 1)))


class BodyFrame(unittest.TestCase):
    """Normal classes and grid follow the frame of the body, not the axes the asset happens to be modelled along."""

    @staticmethod
    def turn(axis, degrees):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        R = np.eye(3)
        i, j = ((1, 2), (2, 0), (0, 1))[axis]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        return R

    def test_a_body_modelled_at_an_angle_gets_the_partition_of_its_own_faces(self):
        V, F, N = rounded_box((0.6, 0.35, 0.4), 0.08, 24)[:3]
        ref, plain = build_atlas(V, F, N, None, 0.25), AtlasOptions(line_smooth=0.0)
        ref0 = build_atlas(V, F, N, None, 0.25, plain)
        for R in (self.turn(2, 45), self.turn(2, 30) @ self.turn(0, 20), self.turn(1, 37) @ self.turn(0, 61) @ self.turn(2, 12)):
            at = build_atlas(V @ R.T, F, N @ R.T, None, 0.25)
            self.assertEqual(at["report"]["patches"], ref["report"]["patches"])
            # where three classes meet, the split depends on the order of the axes within one triangle
            np.testing.assert_allclose(np.sort(at["p_area"]), np.sort(ref["p_area"]), rtol=1e-3, atol=1e-9)
            at = build_atlas(V @ R.T, F, N @ R.T, None, 0.25, plain)
            np.testing.assert_allclose(np.sort(at["p_area"]), np.sort(ref0["p_area"]), rtol=1e-6, atol=1e-9)

    def test_a_body_along_the_object_axes_and_a_body_without_axes_keep_the_object_frame(self):
        for V, F, N in (sheet(24, 1.5, WAVE)[:3], lat_long_sphere(0.5, 24, 48)[:3]):
            a = build_atlas(V, F, N, None, 0.25)
            b = build_atlas(V, F, N, None, 0.25, AtlasOptions(body_frame=False))
            self.assertEqual(a["report"]["patches"], b["report"]["patches"])
            np.testing.assert_array_equal(a["p_area"], b["p_area"])


class ClassLine(unittest.TestCase):
    """The line between two normal classes follows the shape of the surface, not wrinkles much finer than a patch."""

    @staticmethod
    def seam(mesh, **options):
        V, F, N = mesh[:3]
        at = build_atlas(V, F, N, None, 0.25, AtlasOptions(use_uv=False, **options))
        top = at["top"]
        cut = at["tri_chart"][top["e_t1"]] != at["tri_chart"][top["e_t2"]]
        return float(top["e_len"][cut].sum()), at["report"]

    def test_wrinkles_do_not_fray_the_line(self):
        k, a, w = 1.0, 0.0018, 90.0                   # a bowl whose slope passes 1 at x = 1; wrinkles of slope 0.16, a quarter patch long
        bowl = (lambda x, y: k * x * x / 2, lambda x, y: (k * x, 0 * y))
        rough = (lambda x, y: k * x * x / 2 + a * np.sin(w * x) * np.sin(w * y),
                 lambda x, y: (k * x + a * w * np.cos(w * x) * np.sin(w * y), a * w * np.sin(w * x) * np.cos(w * y)))
        plain, _ = self.seam(sheet(100, 2.0, bowl))
        raw, _ = self.seam(sheet(100, 2.0, rough), class_smooth=0.0)
        new, rep = self.seam(sheet(100, 2.0, rough))
        self.assertGreater(raw, 1.3 * plain)
        self.assertLess(new - plain, 0.5 * (raw - plain))
        self.assertEqual(rep["charts"], 2)

    def test_average_keeps_constants_and_large_triangles(self):
        V, F, N = sheet(24, 1.5, WAVE)[:3]
        top = topology(V, F, N, None)
        edges = ~top["e_cut"] if "e_cut" in top else np.ones(len(top["e_t1"]), bool)
        one = np.ones((top["T"], 2))
        np.testing.assert_allclose(_average_over_surface(top, one, edges, 0.1), one, atol=1e-12)
        x = np.random.default_rng(1).normal(size=(top["T"], 3))
        self.assertIs(_average_over_surface(top, x, edges, 0.0), x)
        self.assertLess(np.abs(_average_over_surface(top, x, edges, 1e-3) - x).max(), 0.02)


class SplitTriangles(unittest.TestCase):
    """Triangles are split along the lines between zones and classes; the surface and the triangle indices outside stay."""

    def test_split_keeps_area_edges_and_attributes(self):
        V, F, N, UV = sheet(20, 1.0, WAVE)
        node = F.copy()
        f = np.sin(5 * V[:, 0]) + 0.7 * V[:, 1] - 0.4
        mesh, node2, parent, new = split_triangles(dict(X=V, N=N, UV=UV, F=F), node, f)
        g = carry(f[:, None], new)[:, 0]
        area = lambda X, F: 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)
        self.assertGreater(len(mesh["F"]), len(F))
        np.testing.assert_allclose(np.bincount(parent, area(mesh["X"], mesh["F"])), area(V, F), rtol=1e-12)
        cos = lambda X, F: np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        self.assertTrue(bool(((cos(mesh["X"], mesh["F"]) * cos(V, F)[parent]).sum(1) > 0).all()))
        a, b = topology(V, F, N, UV), topology(mesh["X"], mesh["F"], mesh["N"], mesh["UV"], unit=False)
        self.assertEqual(b["nonmanifold_edges"], 0)
        self.assertAlmostEqual(self.border(mesh["X"], mesh["F"]), self.border(V, F), places=12)
        self.assertEqual(int(b["e_physical"].sum()), int(a["e_physical"].sum()))
        # no triangle has the line in its inside, except next to a vertex the line was moved to
        value = g[node2]
        crossing = (value.min(1) < -0.08 * np.abs(value).max(1) - 1e-12) & (value.max(1) > 0.08 * np.abs(value).max(1) + 1e-12)
        self.assertLess(float(area(mesh["X"], mesh["F"])[crossing].sum()), 0.02)
        same, _, one, none = split_triangles(dict(X=V, N=N, UV=UV, F=F), node, f, np.zeros(len(F), bool))
        self.assertIsNone(none)
        np.testing.assert_array_equal(same["F"], F)

    @staticmethod
    def border(X, F):
        W = np.unique(np.round(X / 1e-9).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)[F]
        e = np.sort(np.stack((W, W[:, [1, 2, 0]]), -1).reshape(-1, 2), 1)
        first, count = np.unique(e, axis=0, return_index=True, return_counts=True)[1:]
        ends = X[np.stack((F, F[:, [1, 2, 0]]), -1).reshape(-1, 2)[first[count == 1]]]
        return float(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum())

    def test_average_is_the_heat_flow(self):
        V, F = sheet(80, 2.0)[:2]                          # a step at x = 1 becomes an error function of the length
        P = V[F]
        area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        x = P.mean(1)[:, 0]
        u = surface_average(P, area, F, np.stack((x > 1, np.ones(len(F))), 1).astype(float), 0.15, steps=16)
        np.testing.assert_allclose(u[:, 1], 1.0, atol=1e-7)
        mid = (V[:, 0] > 0.6) & (V[:, 0] < 1.4)
        expect = 0.5 * (1 + np.array([math.erf((t - 1) / 0.15 / math.sqrt(2)) for t in V[mid, 0]]))
        self.assertLess(np.abs(u[mid, 0] - expect).max(), 0.02)

    def test_indices_outside_are_those_of_the_given_mesh(self):
        mesh = rounded_box((0.6, 0.35, 0.4), 0.08, 24)
        car = carrier(mesh, 0.25)
        chart = car.mesh_chart("s")
        self.assertGreater(len(chart.tri_source), len(mesh[1]))
        patch, bins, q = draws(car, 20_000, 5)
        x, _, _ = car.rays(patch, bins, q)
        prim = chart.parent(patch, q[:, 0], q[:, 1])
        self.assertLess(int(prim.max()), len(mesh[1]))
        tri = torch.as_tensor(mesh[0][mesh[1]])[prim]     # the point lies in the triangle reported for it
        n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        d = [((torch.linalg.cross(tri[:, (k + 1) % 3] - tri[:, k], x - tri[:, k]) * n).sum(-1) / (n * n).sum(-1)) for k in range(3)]
        self.assertGreater(float(torch.stack(d).min()), -1e-9)
        got, u, v, _, _, normal = car.locate(torch.zeros(len(x), dtype=torch.long), x, prim=prim)
        self.assertGreater(float((got == patch).double().mean()), 0.999)
        # the normal is the interpolated normal of the given triangle, not one interpolated again after normalising
        w = torch.stack((d[1], d[2], d[0]), 1)
        expect = (torch.as_tensor(mesh[2][mesh[1]])[prim] * w[..., None]).sum(1)
        expect = expect / torch.linalg.norm(expect, dim=-1, keepdim=True)
        self.assertLess(float((normal - expect).abs().max()), 1e-9)

    def test_indices_outside_with_packed_charts_and_degenerate_triangles(self):
        # a split body, loose crumbs that are packed, and triangles without area, in one mesh
        X, F, N = rounded_box((0.6, 0.35, 0.4), 0.08, 24)[:3]
        parts, faces, normals, count = [X], [F, np.zeros((3, 3), F.dtype)], [N], len(X)
        for k in range(6):
            x, f, n = rounded_box((0.02, 0.015, 0.01), 0.002, 4)[:3]
            parts.append(x + (0.5 + 0.03 * k, 0.0, 0.0)); faces.append(f + count); normals.append(n); count += len(x)
        mesh = np.concatenate(parts), np.concatenate(faces), np.concatenate(normals)
        at = build_atlas(*mesh, patch_size=0.25)
        self.assertGreater(at["report"]["packed_charts"], 0)
        self.assertGreater(at["report"]["triangles_split"], len(mesh[1]))
        P, Q = mesh[0][mesh[1]], at["top"]["X"][at["top"]["F"]]
        np.testing.assert_array_equal(np.unique(at["source"]), np.arange(len(P)))
        area = lambda P: 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        np.testing.assert_allclose(np.bincount(at["source"], area(Q)), area(P), atol=1e-12)
        car = carrier(mesh, 0.25)
        patch, bins, q = draws(car, 20_000, 5)
        x = car.rays(patch, bins, q)[0]
        prim = car.mesh_chart("s").parent(patch, q[:, 0], q[:, 1])
        got = car.locate(torch.zeros(len(x), dtype=torch.long), x, prim=prim)[0]
        self.assertGreater(float((got == patch).double().mean()), 0.999)

    def test_pieces_below_a_patch_are_split_like_all_others(self):
        mesh = rounded_box((0.6, 0.35, 0.4), 0.08, 24)
        X, F = mesh[0], mesh[1]
        surface = 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1).sum()
        for size in (math.sqrt(surface * 4.0), math.sqrt(surface * 1.01), math.sqrt(surface * 0.2)):
            at = build_atlas(*mesh[:3], patch_size=size)
            self.assertGreater(at["report"]["triangles_split"], len(F))
            self.assertAlmostEqual(float(at["p_area"].sum()) / surface, 1.0, places=10)      # no triangle is edge-on to its chart

    def test_lines_on_a_part_much_thinner_than_a_patch(self):
        """A ring of radius 0.02 and thickness 0.006 at patches of 0.25. The lines between its classes are shortest when the normals are averaged over a part of the thickness; over a tenth of a patch, which is more than the ring is
        thick, the average says little about it, and along the edges of the triangles the lines have teeth."""
        around, about, R, r = 90, 24, 0.02, 0.003
        i, j = np.meshgrid(np.arange(around), np.arange(about), indexing="ij")
        a = 2 * np.pi * i / around
        b = 2 * np.pi * (j / about + 1.6 * np.sin(3 * a) / about) + 0.07              # (the rows of the mesh wind to and fro)
        N = np.stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)), -1).reshape(-1, 3)
        V = r * N + R * np.stack((np.cos(a), np.sin(a), 0 * a), -1).reshape(-1, 3)
        at = lambda i, j: (i % around) * about + j % about
        F = np.array([t for i in range(around) for j in range(about) for t in ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))])
        fitted, free, edges = (ClassLine.seam((V, F, N), **o)[0] for o in ({}, dict(line_fit=1e9), dict(line_smooth=0.0)))
        self.assertLess(fitted, 0.85 * free)
        self.assertLess(fitted, 0.8 * edges)

    def test_lines_of_the_wrinkled_bowl_are_short(self):
        k, a, w = 1.0, 0.0018, 90.0
        rough = (lambda x, y: k * x * x / 2 + a * np.sin(w * x) * np.sin(w * y),
                 lambda x, y: (k * x + a * w * np.cos(w * x) * np.sin(w * y), a * w * np.sin(w * x) * np.cos(w * y)))
        mesh = sheet(100, 2.0, rough)
        edges = ClassLine.seam(mesh, line_smooth=0.0)[0]
        split, rep = ClassLine.seam(mesh)
        self.assertLess(split, 0.9 * edges)
        self.assertEqual(rep["charts"], 2)

    def test_triangles_larger_than_a_patch_are_split_too(self):
        V, F, N = lat_long_sphere(2.0, 6, 9)[:3]                                      # edges up to six patches long
        (edges, _), (split, rep) = ClassLine.seam((V, F, N), line_smooth=0.0), ClassLine.seam((V, F, N))
        self.assertGreater(rep["triangles_split"], len(F))
        self.assertLess(split, 0.75 * edges)


class Addressing(unittest.TestCase):
    def test_round_trip(self):
        for name, (mesh, size) in cases().items():
            m = pose(0.7, (0.4, -1.1, 0.3))
            car = carrier(mesh, size, m)
            chart = car.mesh_chart("s")
            patch, bins, q = draws(car, 20_000, 3)
            x, _, w = car.rays(patch, bins, q)
            srf = torch.zeros(len(patch), dtype=torch.long)
            for prim in (chart.parent(patch, q[:, 0], q[:, 1]), None):
                pa, ba, qa, _ = car.address(srf, x, w, prim=prim)
                self.assertTrue(bool((pa == patch).all()), msg=name)
                self.assertTrue(bool((ba == bins).all()), msg=name)
                self.assertLess(float((qa - q).abs().max()), 1e-7, msg=name)

    def test_the_ends_of_a_chart_lie_on_the_mesh(self):
        """A patch may end in a row of vertices on one line, exactly or but for rounding, and the sweep parameter of that line can round
        beyond them: the points at u = 0 and u = 1 are those the points inside tend to."""
        rng = np.random.default_rng(5)
        V, F, _, _ = sheet(1, 1.0)
        apart = np.concatenate([V * s + o for s, o in zip(rng.uniform(.2, .4, (60, 1)), np.stack((np.arange(60) * 1., rng.uniform(0, 1, 60), rng.uniform(0, 1, 60)), 1))])
        squares = (apart, np.concatenate([F + 4 * k for k in range(60)]))
        beyond = 0
        for name, (mesh, size) in dict(cases(), squares=(squares, .5)).items():
            chart = carrier(mesh, size).mesh_chart("s")
            for table in (True, False):                                 # by the tables of the sections, by the sweep
                chart.x_key = chart.x_key if table else None
                beyond += int((chart.p_amin + (chart.p_amax - chart.p_amin) > chart.p_amax).sum())
                patch = torch.arange(chart.G).repeat_interleave(5)
                v = torch.linspace(0, 1, 5, dtype=DT).repeat(chart.G)
                for end, inside in ((0., 1e-8), (1., 1 - 1e-8)):
                    x, near = (chart.points(patch, torch.full_like(v, u), v)[0] for u in (end, inside))
                    self.assertLess(float((x - near).abs().max()), 2e-4 * size, msg=name)
        self.assertGreater(beyond, 0)                                   # the case is there

    def test_strips_of_the_sweep_parameter_give_the_sweep_over_all_pieces(self):
        for name, (mesh, size) in cases().items():
            car = carrier(mesh, size, pose(0.7, (0.4, -1.1, 0.3)))
            chart = car.mesh_chart("s")
            self.assertLessEqual(len(chart.b_piece), 4 * chart.pieces + int(chart.b_n.sum()), msg=name)
            patch, bins, q = draws(car, 20_000, 5)
            edge = q.clone()                             # the rim of the patches, for the inverse map
            edge[:500, 0], edge[500:1000, 0], edge[1000:1500, 1], edge[1500:2000, 1] = 0., 1., 0., 1.
            srf = torch.zeros(len(patch), dtype=torch.long)

            def run():
                x, n, w = car.rays(patch, bins, q)
                prim = chart.parent(patch, q[:, 0], q[:, 1])
                return (x, n, car.rays(patch, bins, edge)[0], car.chart_density(patch, q), prim,
                        car.address(srf, x, w, prim=prim), car.address(srf, x, w))

            tables, chart.x_key = chart.x_key, None      # the sweeps themselves (the section tables have their own test)
            strips = run()
            lists, chart.b_piece = chart.b_piece, None   # every piece of the patch, as before the strips
            whole = run()
            chart.b_piece, chart.x_key = lists, tables
            for a, b in zip(strips[:4], whole[:4]):
                self.assertLess(float((a - b).abs().max()), 1e-12, msg=name)
            self.assertTrue(bool((strips[4] == whole[4]).all()), msg=name)
            for a, b in zip(strips[5:], whole[5:]):
                self.assertTrue(bool((a[0] == b[0]).all()) and bool((a[1] == b[1]).all()), msg=name)
                self.assertLess(float((a[2] - b[2]).abs().max()), 1e-12, msg=name)

    def test_tables_of_the_sections_between_vertices_give_the_sweeps(self):
        for name, (mesh, size) in cases().items():
            car = carrier(mesh, size, pose(0.7, (0.4, -1.1, 0.3)))
            chart = car.mesh_chart("s")
            self.assertIsNotNone(chart.x_key, msg=name)
            patch, bins, q = draws(car, 20_000, 5)
            edge = q.clone()                             # the rim of the patches, for the inverse map
            edge[:500, 0], edge[500:1000, 0], edge[1000:1500, 1], edge[1500:2000, 1] = 0., 1., 0., 1.
            srf = torch.zeros(len(patch), dtype=torch.long)
            swept = {}

            def counted(kind):
                inner = getattr(chart, kind)

                def call(*args, **kwargs):
                    swept[kind] = swept.get(kind, 0) + len(args[0])
                    return inner(*args, **kwargs)
                return call

            def run():
                x, n, w = car.rays(patch, bins, q)
                prim = chart.parent(patch, q[:, 0], q[:, 1])
                return (x, n, car.rays(patch, bins, edge)[0], prim, car.address(srf, x, w, prim=prim), car.address(srf, x, w))

            chart._coords_sweep, chart._place_sweep = counted("_coords_sweep"), counted("_place_sweep")
            tables = run()
            del chart._coords_sweep, chart._place_sweep
            # five maps of 20,000 points each went through the tables; the sweeps took what the tables leave out
            self.assertLess(swept.get("_coords_sweep", 0), 400, msg=name)
            self.assertLess(swept.get("_place_sweep", 0), 3000, msg=name)
            keep, chart.x_key = chart.x_key, None
            sweeps = run()
            chart.x_key = keep
            for a, b in zip(tables[:3], sweeps[:3]):
                self.assertLess(float((a - b).abs().max()), 1e-10, msg=name)
            self.assertTrue(bool((tables[3] == sweeps[3]).all()), msg=name)
            for a, b in zip(tables[4:], sweeps[4:]):
                self.assertTrue(bool((a[0] == b[0]).all()) and bool((a[1] == b[1]).all()), msg=name)
                self.assertLess(float((a[2] - b[2]).abs().max()), 1e-10, msg=name)

    def test_two_sided(self):
        car = carrier(sheet(8, 1.0), 0.25, two_sided=True)
        self.assertEqual(car.NP, 32)
        patch, bins, q = draws(car, 4000, 4)
        x, n, w = car.rays(patch, bins, q)
        pa, _, _, _ = car.address(torch.zeros(len(patch), dtype=torch.long), x, w)
        self.assertTrue(bool((pa == patch).all()))


class RigidEdits(unittest.TestCase):
    def test_edit_keeps_identity_addresses_and_correspondence(self):
        mesh, size = rounded_box((0.6, 0.35, 0.4), 0.08, 24), 0.25
        base = pose(0.4, (0.2, 0.1, -0.3))
        car = carrier(mesh, size, base)
        chart = car.mesh_chart("s")
        identity = car.identity
        patch, bins, q = draws(car, 20_000, 6)
        x0, _, w0 = car.rays(patch, bins, q)
        prim = chart.parent(patch, q[:, 0], q[:, 1])
        table0 = node_correspondence(car, 5)
        for k, edit in enumerate((pose(1.9, (1.0, -2.0, 0.5), (0, 1, 1)), pose(-0.8, (-3.0, 0.2, 0.9), (2, -1, 0.3)), base)):
            car.set_pose("s", tuple(edit.reshape(-1).tolist()))
            delta = torch.as_tensor(edit @ np.linalg.inv(base))
            x = x0 @ delta[:3, :3].T + delta[:3, 3]
            w = w0 @ delta[:3, :3].T
            pa, ba, qa, _ = car.address(torch.zeros(len(patch), dtype=torch.long), x, w, prim=prim)
            self.assertTrue(bool((pa == patch).all()) and bool((ba == bins).all()))
            self.assertLess(float((qa - q).abs().max()), 1e-7)
            self.assertEqual(car.identity, identity)
            self.assertIs(car.mesh_chart("s"), chart)                    # no repartition
            car.__dict__.pop("_node_correspondence", None)
            table = node_correspondence(car, 5)
            for key in ("patch", "node", "group"):
                self.assertTrue(torch.equal(table[key], table0[key]), msg=f"edit {k}: {key}")
        other = carrier(mesh, size, pose(1.9, (1.0, -2.0, 0.5), (0, 1, 1)))
        self.assertEqual(other.identity, identity)
        self.assertTrue(torch.equal(other.mesh_chart("s").t_ab, chart.t_ab))
        self.assertTrue(torch.equal(other.patch_area, car.patch_area))

    def test_grid_identity_does_not_depend_on_the_unwrap(self):
        V, F, N, UV = sheet(8, 1.0, WAVE)
        a = SurfaceCarrier([SurfaceSpec("s", "mesh", IDENTITY, 0.25, MeshData(V, F, N), partition="grid")], device="cpu")
        b = SurfaceCarrier([SurfaceSpec("s", "mesh", IDENTITY, 0.25, MeshData(V, F, N, UV), partition="grid")], device="cpu")
        self.assertEqual(a.identity, b.identity)
        c = SurfaceCarrier([SurfaceSpec("s", "mesh", IDENTITY, 0.25, MeshData(V, F, N, UV), partition="atlas")], device="cpu")
        d = SurfaceCarrier([SurfaceSpec("s", "mesh", IDENTITY, 0.25, MeshData(V, F, N, 2 * UV), partition="atlas")], device="cpu")
        self.assertNotEqual(a.identity, c.identity)
        self.assertNotEqual(c.identity, d.identity)


class Readout(unittest.TestCase):
    def constant(self, car):
        field = FunctionalField(car, 5, 3, dtype=DT)
        v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
        plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT)
        axis = torch.tensor([.25, .5, .25], dtype=DT)
        angular = (axis[:, None] * axis[None, :]).reshape(-1)
        v[:] = (car.patch_area[:, None, None, None, None] * car.bin_projected[None, :, None, None, None]
                * (car.node_mass(5)[:, :, None] * plain[None, None, :])[:, None, :, :, None] * angular[None, None, None, None, :])[..., None]
        return field

    def test_constant_field_and_joined_nodes(self):
        for name, mesh, size in (("sheet", sheet(24, 1.5, WAVE), 0.25), ("box", rounded_box((0.6, 0.35, 0.4), 0.08, 24), 0.25),
                                 ("cube", cube(0.35), 0.35)):
            car = carrier(mesh, size)
            field = self.constant(car)
            patch, bins, q = draws(car, 5000, 8)
            total = float(field.values.sum())
            assemble_values(field.values, car, field.lattice.sizes)
            self.assertLess(float((field.radiance(patch, bins, q) - 1).abs().max()), 1e-9)
            self.assertLess(abs(float(field.values.sum()) / total - 1), 1e-12)       # the assembly conserves the flux
            assemble_values(field.values, car, field.lattice.sizes, reconstruct=True)
            self.assertLess(float((field.radiance(patch, bins, q) - 1).abs().max()), 1e-9)
            t = node_correspondence(car, 5)
            groups = int(t["group"].max()) + 1
            chart = car.patch_chart[t["patch"]]
            lo = torch.full((groups,), 1 << 40).scatter_reduce(0, t["group"], chart, "amin")
            hi = torch.full((groups,), -(1 << 40)).scatter_reduce(0, t["group"], chart, "amax")
            across = int((lo != hi).sum())
            if name == "cube":
                self.assertEqual(across, 0)                  # never across a crease
            if name == "box":
                self.assertGreater(across, 0)                # the charts of a smooth surface share nodes along their line

    def test_neighbouring_patches_of_a_smooth_chart_share_their_nodes(self):
        car = carrier(sheet(24, 1.5, WAVE), 0.25)
        t = node_correspondence(car, 5)
        self.assertGreater(len(t["patch"]) / (car.NP * 16), 0.6)


if __name__ == "__main__":
    unittest.main()
