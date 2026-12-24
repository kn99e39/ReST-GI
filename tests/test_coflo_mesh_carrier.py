"""Mesh surfaces of the surface carrier: partition, area-uniform charts, addressing and rigid edits (CPU)."""

import math
import unittest

import numpy as np
import torch

from coflo.geometry.mesh import MeshChart, MeshData, closed, partition
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec

IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def rigid(angle, t, scale=1.0):
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    return ((c, -s, 0, t[0]), (s, c, 0, t[1]), (0, 0, scale, t[2]), (0, 0, 0, 1))


def uv_sphere(radius, rings=24, segments=48, centre=(0, 0, 0)):
    """Closed sphere with outward winding and vertex normals."""
    verts, faces = [(0, 0, radius)], []
    for i in range(1, rings):
        th = math.pi * i / rings
        for j in range(segments):
            ph = 2 * math.pi * j / segments
            verts.append((radius * math.sin(th) * math.cos(ph), radius * math.sin(th) * math.sin(ph), radius * math.cos(th)))
    verts.append((0, 0, -radius))
    ring = lambda i, j: 1 + (i - 1) * segments + j % segments
    for j in range(segments):
        faces.append((0, ring(1, j), ring(1, j + 1)))
        faces.append((len(verts) - 1, ring(rings - 1, j + 1), ring(rings - 1, j)))
    for i in range(1, rings - 1):
        for j in range(segments):
            faces.append((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)))
            faces.append((ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)))
    V = np.array(verts, np.float64)
    return MeshData(V + np.array(centre), np.array(faces), V / radius)


def sheet(nx, ny, sx, sy, height=lambda x, y: 0 * x):
    """Open height-field sheet over [0, sx] x [0, sy] with face normals (+z side is the front)."""
    xs, ys = np.meshgrid(np.linspace(0, sx, nx + 1), np.linspace(0, sy, ny + 1), indexing="ij")
    V = np.stack((xs, ys, height(xs, ys)), -1).reshape(-1, 3)
    idx = lambda i, j: i * (ny + 1) + j
    F = []
    for i in range(nx):
        for j in range(ny):
            F.append((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)))
            F.append((idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))
    return MeshData(V, np.array(F))


def cube(half):
    """Closed cube with outward winding and face normals."""
    V = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)], np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    F = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return MeshData(V, np.array(F))


def mesh_area(mesh, scale=1.0):
    t = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()) * scale ** 2


class PartitionTests(unittest.TestCase):
    def test_clipping_keeps_area_and_cells(self):
        mesh = uv_sphere(.7)
        part = partition(np.asarray(mesh.vertices), np.asarray(mesh.faces), .25)
        p = part["pieces"]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        self.assertAlmostEqual(area.sum(), mesh_area(mesh), delta=1e-12)
        rel = (p - part["origin"]) / .25 - part["cell"][:, None, :]
        self.assertGreater(rel.min(), -1e-9)
        self.assertLess(rel.max(), 1 + 1e-9)

    def test_large_triangles_give_planar_cell_charts(self):
        """Two triangles over a 3 x 2 floor: 96 full-cell patches whose chart is the planar cell chart."""
        mesh = sheet(1, 1, 3.0, 2.0)
        chart = MeshChart(mesh, IDENTITY, .25)
        self.assertEqual(chart.G, 96)
        torch.testing.assert_close(chart.patch_area, torch.full((96,), .0625, dtype=torch.float64), atol=1e-12, rtol=0)
        gen = torch.Generator().manual_seed(3)
        patch = torch.randint(0, 96, (4096,), generator=gen)
        u, v = torch.rand((2, 4096), generator=gen, dtype=torch.float64)
        x, t, n = chart.points(patch, u, v)
        cell = torch.floor(x[:, :2] / .25)
        torch.testing.assert_close(x[:, 0] / .25 - cell[:, 0], u, atol=1e-9, rtol=0)
        torch.testing.assert_close(x[:, 1] / .25 - cell[:, 1], v, atol=1e-9, rtol=0)
        torch.testing.assert_close(n, torch.tensor([0., 0., 1.], dtype=torch.float64).expand_as(n))
        torch.testing.assert_close(t, torch.tensor([1., 0., 0.], dtype=torch.float64).expand_as(t))

    def test_closed_after_weld(self):
        mesh = cube(.5)
        self.assertTrue(closed(mesh.vertices, mesh.faces))
        V = np.asarray(mesh.vertices)[np.asarray(mesh.faces)].reshape(-1, 3)        # every corner split
        self.assertTrue(closed(V, np.arange(len(V)).reshape(-1, 3)))
        open_sheet = sheet(4, 4, 1, 1)
        self.assertFalse(closed(open_sheet.vertices, open_sheet.faces))


class MeshCarrierTests(unittest.TestCase):
    def setUp(self):
        wave = lambda x, y: .15 * np.sin(3 * x) * np.cos(2 * y)
        self.meshes = dict(ball=uv_sphere(.45), wave=sheet(40, 30, 2.0, 1.5, wave), rivet=cube(.02))
        self.specs = [SurfaceSpec("floor", "rect", rigid(0, (0, 0, 0), 2.0), .5),
                      SurfaceSpec("ball", "mesh", rigid(.3, (1, 1, .8)), .25, self.meshes["ball"], partition="grid"),
                      SurfaceSpec("wave", "mesh", rigid(-.4, (-1.5, .2, .6), 1.2), .25, self.meshes["wave"], True, partition="grid"),
                      SurfaceSpec("rivet", "mesh", rigid(0, (.3, -.6, .5)), .25, self.meshes["rivet"], partition="grid"),
                      SurfaceSpec("panel", "rect", rigid(1.1, (-.5, -1, 1), .5), .25, None, True),
                      SurfaceSpec("box", "box", rigid(.2, (1.2, -1.2, .3), .3), .2)]
        self.carrier = SurfaceCarrier(self.specs, device="cpu")
        self.gen = torch.Generator().manual_seed(11)

    def addresses(self, n, surfaces=None):
        c = self.carrier
        pool = torch.arange(c.NP)
        if surfaces is not None:
            pool = torch.nonzero(torch.isin(c.patch_surface, torch.tensor([c.index[s] for s in surfaces])))[:, 0]
        patch = pool[torch.randint(0, len(pool), (n,), generator=self.gen)]
        bins = torch.randint(0, c.NB, (n,), generator=self.gen)
        q = torch.rand((n, 4), generator=self.gen, dtype=torch.float64) * .98 + .01
        return patch, bins, q

    def test_areas(self):
        c = self.carrier
        area = lambda name: float(c.patch_area[c.patch_surface == c.index[name]].sum())
        self.assertAlmostEqual(area("ball"), mesh_area(self.meshes["ball"]), delta=1e-10)
        self.assertAlmostEqual(area("wave"), 2 * mesh_area(self.meshes["wave"], 1.2), delta=1e-10)
        self.assertAlmostEqual(area("rivet"), 6 * .04 ** 2, delta=1e-12)
        self.assertAlmostEqual(area("panel"), 2 * 1.0, delta=1e-12)
        self.assertEqual(int((c.patch_surface == c.index["rivet"]).sum()), 6)       # a part below the patch size
        self.assertEqual(int(c.patch_side.sum()), c.mesh_chart("wave").G + 16)
        self.assertEqual(c.two_sided.tolist(), [False, False, True, False, True, False])

    def test_round_trip(self):
        c = self.carrier
        patch, bins, q = self.addresses(6000)
        p, n, w = c.rays(patch, bins, q)
        self.assertTrue(bool(((w * n).sum(-1) > 0).all()))
        surface = c.patch_surface[patch]
        patch2, bins2, q2, _ = c.address(surface, p, w)
        self.assertTrue(torch.equal(patch, patch2))
        self.assertTrue(torch.equal(bins, bins2))
        torch.testing.assert_close(q, q2, atol=1e-8, rtol=0)
        located = c.locate(surface, p, patch=patch)
        self.assertTrue(torch.equal(located[0], patch))
        torch.testing.assert_close(located[5], n, atol=1e-12, rtol=0)

    def test_triangle_index_gives_the_same_address(self):
        c = self.carrier
        for name in ("ball", "wave", "rivet"):
            patch, bins, q = self.addresses(1500, [name])
            p, _, w = c.rays(patch, bins, q)
            base = c.face_base[c._surface_faces[c.index[name]][0]]
            prim = c.mesh_chart(name).parent(patch - base, q[:, 0], q[:, 1])
            surface = c.patch_surface[patch]
            a = c.address(surface, p, w)
            b = c.address(surface, p, w, prim)
            self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
            torch.testing.assert_close(a[2], b[2], atol=1e-12, rtol=0)
            jitter = p + 2e-6 * torch.randn(p.shape, generator=self.gen, dtype=torch.float64)   # float32 hit points
            d = c.address(surface, jitter, w, prim)
            self.assertGreater(float((d[0] == patch).double().mean()), .995)
            same = (d[0] == patch) & (c.patch_area[patch] > 1e-3)        # the shift in q grows as a patch shrinks
            self.assertLess(float((d[2][same, :2] - q[same, :2]).abs().max()), 2e-3)

    def test_charts_are_uniform_in_area(self):
        """A regular (u, v) grid maps to points whose mean is the area centroid of the patch, and every triangle
        receives points in proportion to its area."""
        c = self.carrier
        chart = c.mesh_chart("ball")
        k = 96
        g = (torch.arange(k, dtype=torch.float64) + .5) / k
        u, v = torch.meshgrid(g, g, indexing="ij")
        worst = 0.
        for patch in torch.linspace(0, chart.G - 1, 12).long().tolist():
            x, _, _ = chart.points(torch.full((k * k,), patch), u.reshape(-1), v.reshape(-1))
            worst = max(worst, float(torch.linalg.norm(x.mean(0) - chart.p_centre[patch])))
            parent = chart.parent(torch.full((k * k,), patch), u.reshape(-1), v.reshape(-1))
            rows = slice(int(chart.p_off[patch]), int(chart.p_off[patch] + chart.p_cnt[patch]))
            ab, rho, owner = chart.t_ab[rows], chart.t_rho[rows], chart.t_parent[rows]
            piece_area = rho * 0.5 * ((ab[:, 2] - ab[:, 0]) * (ab[:, 5] - ab[:, 1]) - (ab[:, 4] - ab[:, 0]) * (ab[:, 3] - ab[:, 1])).abs()
            expected = torch.zeros(chart.triangles, dtype=torch.float64).index_add_(0, owner, piece_area) / chart.patch_area[patch]
            got = torch.bincount(parent, minlength=chart.triangles).double() / (k * k)
            self.assertLess(float((got - expected).abs().max()), 2.5 / k)
        self.assertLess(worst, 2e-3 * .25)

    def test_rigid_edit_preserves_addresses(self):
        c = self.carrier
        patch, bins, q = self.addresses(3000)
        before = c.rays(patch, bins, q)
        moves = dict(ball=rigid(1.4, (-.2, .3, 1.1)), wave=rigid(.9, (.4, -.3, .9), 1.2), panel=rigid(-.2, (.1, .1, 1.2), .5))
        for name, m in moves.items():
            c.set_pose(name, m)
        after = c.rays(patch, bins, q)
        surface = c.patch_surface[patch]
        patch2, bins2, q2, _ = c.address(surface, after[0], after[2])
        self.assertTrue(torch.equal(patch, patch2) and torch.equal(bins, bins2))
        torch.testing.assert_close(q, q2, atol=1e-8, rtol=0)
        for name, m in moves.items():
            rows = surface == c.index[name]
            new, old = (torch.tensor(x, dtype=torch.float64) for x in (m, self.specs[c.index[name]].to_world))
            d = new @ torch.linalg.inv(old)
            torch.testing.assert_close(after[0][rows], before[0][rows] @ d[:3, :3].T + d[:3, 3], atol=1e-10, rtol=0)
            torch.testing.assert_close(after[2][rows], before[2][rows] @ d[:3, :3].T, atol=1e-10, rtol=0)
        still = ~torch.isin(surface, torch.tensor([c.index[n] for n in moves]))
        torch.testing.assert_close(after[0][still], before[0][still], atol=0, rtol=0)
        with self.assertRaises(ValueError):
            c.set_pose("ball", rigid(0, (0, 0, 0), 2.0))

    def test_back_side(self):
        c = self.carrier
        for name in ("wave", "panel"):
            patch, bins, q = self.addresses(800, [name])
            p, n, w = c.rays(patch, bins, q)
            surface = c.patch_surface[patch]
            back = c.patch_side[patch]
            self.assertTrue(bool(back.any()) and bool((~back).any()))
            flipped = c.address(surface, p, -w)[0]
            self.assertTrue(bool((c.patch_side[flipped] != back).all()))
            self.assertTrue(torch.equal(c.address(surface, p, w)[0], patch))
            twin = c.rays(flipped, bins, c.address(surface, p, -w)[2])
            torch.testing.assert_close(twin[0], p, atol=1e-8, rtol=0)             # same point, other side
            torch.testing.assert_close(twin[1], -n, atol=1e-8, rtol=0)

    def test_primitive_path_is_unchanged_by_optional_arguments(self):
        c = self.carrier
        patch, bins, q = self.addresses(1000, ["floor", "box"])
        p, _, w = c.rays(patch, bins, q)
        surface = c.patch_surface[patch]
        a = c.address(surface, p, w)
        b = c.address(surface, p, w, torch.zeros(len(p), dtype=torch.long))
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    unittest.main()
