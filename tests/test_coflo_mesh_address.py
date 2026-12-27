"""The address of hits on mesh surfaces by a kernel (coflo.geometry.mesh_address) against the charts' own (SurfaceCarrier.address_by_charts)."""
import math
import unittest
from unittest import mock

import numpy as np
import torch

from coflo.geometry import mesh_address as ma
from coflo.geometry.atlas import AtlasChart
from coflo.geometry.mesh import MeshData
from coflo.geometry.mesh_address import BASES, BY_INTERVAL, BY_PATCH, BY_TABLES, mesh_address
from coflo.physical.cuda_kernel import Program
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from tests.test_coflo_mesh_carrier import cube, rigid, sheet, uv_sphere

FLOOR = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def carrier():
    """A rectangle and three meshes: a smooth closed sphere, a bowl with a back side, a cube of flat faces."""
    bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))
    return SurfaceCarrier([SurfaceSpec("floor", "rect", FLOOR, .5), SurfaceSpec("ball", "mesh", rigid(.3, (.1, 0., .9)), .3, uv_sphere(.35)),
                           SurfaceSpec("bowl", "mesh", rigid(-.2, (-.6, -.5, .31)), .3, bowl, True), SurfaceSpec("cube", "mesh", rigid(1.1, (.5, .4, .3)), .2, cube(.2))], device="cuda")


def winding(columns=96, rows=4, over=.008):
    """A ramp that winds a little more than once around, with texture coordinates that are its view from above: a chart in which its two ends lie over each other. The
    vertices stand unevenly, so that edges of the one end cross edges of the other there."""
    phi, r = np.meshgrid(np.linspace(0, 2 * math.pi * (1 + over), columns + 1), np.linspace(.6, 1., rows + 1), indexing="ij")
    V = np.stack((r * np.cos(phi), r * np.sin(phi), .06 * phi), -1).reshape(-1, 3)
    V[:, :2] += np.random.default_rng(2).uniform(-.012, .012, (len(V), 2))
    at = lambda i, j: i * (rows + 1) + j
    F = [t for i in range(columns) for j in range(rows) for t in ((at(i, j), at(i, j + 1), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i + 1, j)))]
    return MeshData(V, np.array(F), None, V[:, :2] * .5 + .5)


def hits(car, n, seed):
    """Random points of the mesh surfaces with their triangles and directions away from either side, and some points of the rectangle."""
    gen, out = np.random.default_rng(seed), []
    for i, spec in enumerate(car.specs):
        if spec.kind != "mesh":
            p = np.concatenate((gen.uniform(-1, 1, (n // 8, 2)), np.zeros((n // 8, 1))), 1)
            out.append((np.full(len(p), i), np.zeros(len(p), np.int64), p, np.array([0., 0., 1.]) + .5 * gen.normal(size=(len(p), 3))))
            continue
        V, F, pose = np.asarray(spec.mesh.vertices, np.float64), np.asarray(spec.mesh.faces), car.world[i][0].numpy()
        prim = gen.integers(0, len(F), n)
        w = gen.dirichlet((1., 1., 1.), n)
        x = (V[F[prim]] * w[..., None]).sum(1)
        normal = np.cross(V[F[prim, 1]] - V[F[prim, 0]], V[F[prim, 2]] - V[F[prim, 0]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        side = np.where(gen.random(n) < .5, 1., -1.)[:, None] if spec.two_sided else 1.
        noise = gen.normal(size=(n, 3))
        away = side * normal + .7 * noise
        away = np.where((away * normal).sum(1, keepdims=True) * side > .05, away, side * normal + .05 * noise)       # (never along the normal itself, which has no azimuth)
        out.append((np.full(n, i), prim, x @ pose[:3, :3].T + pose[:3, 3], away @ pose[:3, :3].T))
    surface, prim, point, away = (np.concatenate(x) for x in zip(*out))
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    cuda = lambda x, t: torch.as_tensor(x, dtype=t, device="cuda")
    return cuda(surface, torch.long), cuda(prim, torch.long), cuda(point, torch.float64), cuda(away, torch.float64)


@unittest.skipUnless(torch.cuda.is_available(), "the kernel runs on the GPU")
class MeshAddressTest(unittest.TestCase):
    def test_the_kernel_gives_the_address_that_the_charts_give(self):
        car = carrier()
        fast = mesh_address(car)
        self.assertEqual(len(fast.surfaces), 3)
        for step in (None, ("ball", rigid(1.3, (-.3, .2, .7))), ("bowl", rigid(.5, (.2, -.6, .4)))):       # at the first poses, and after edits
            if step is not None:
                car.set_pose(*step)
            surface, prim, point, away = hits(car, 20000, 3)
            new, old = car.address(surface, point, away, prim), car.address_by_charts(surface, point, away, prim)
            on_mesh = surface > 0
            self.assertGreater(fast.answered, .999 * int(on_mesh.sum()))                                  # the kernel's own answers: all but triangles in no chart
            self.assertLessEqual(fast.answered, int(on_mesh.sum()))
            same = new[0] == old[0]
            self.assertLess(int((~same).sum()), 5)                                                      # (a point on the line between two patches)
            self.assertTrue(bool(same[~on_mesh].all()))
            torch.testing.assert_close(new[2][same][:, :2], old[2][same][:, :2], rtol=0, atol=1e-7)       # measured 1e-8: the kernel may contract a product and a sum
            bins = same & (new[1] == old[1])
            self.assertLess(int((same & ~bins).sum()), 5)
            torch.testing.assert_close(new[2][bins][:, 2:], old[2][bins][:, 2:], rtol=0, atol=1e-7)
            torch.testing.assert_close(new[3], old[3], rtol=0, atol=1e-9)
            back = new[0][surface == 2] >= car.face_base[car._surface_faces[2][0]] + car._charts[2][0].G
            self.assertGreater(int(back.sum()), 5000)                                                   # both sides of the bowl were asked
            self.assertGreater(int((~back).sum()), 5000)

    def test_where_a_chart_lies_over_itself_the_pieces_on_the_line_of_a_hit_give_its_address(self):
        """The tables do not answer in intervals in which the pieces change their order. The sweep over the pieces that the line meets does, with the address that the
        sweep over the whole patch gives and the charts' own."""
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", FLOOR, .5), SurfaceSpec("winding", "mesh", rigid(.4, (.1, .2, .3)), 2.5, winding(), True, partition="atlas")], device="cuda")
        fast = mesh_address(car)
        surface, prim, point, away = (x[5000:] for x in hits(car, 40000, 3))                            # (without the floor's points)
        tables, interval, patch = (fast.by(first, surface, point, away, prim) for first in (BY_TABLES, BY_INTERVAL, BY_PATCH))
        swept = tables[3] == BY_INTERVAL
        self.assertGreater(int(swept.sum()), 200)                                                       # 517 of 40,000
        self.assertEqual(int((tables[3] == BY_TABLES).sum() + swept.sum()), len(surface))               # none needs the whole patch
        self.assertTrue(bool((interval[3] == BY_INTERVAL).all()) and bool((patch[3] == BY_PATCH).all()))
        charts = car.address_by_charts(surface, point, away, prim)
        for other in (tables, interval, charts):
            self.assertTrue(torch.equal(other[0], patch[0]) and torch.equal(other[1], patch[1]))
            torch.testing.assert_close(other[2], patch[2], rtol=0, atol=1e-11)                          # the tables 4e-13, the interval 6e-16, the charts 4e-13
        self.assertTrue(torch.equal(fast(surface, point, away, prim)[2], tables[2]))
        # the loops of that sweep end after as many pieces as the patch has, whatever the lists say: a longer list is no list of these tables, and the patch is swept
        count = fast._members["p_cnt"]
        kept = count.clone()
        try:
            count.fill_(1)
            cut = fast.by(BY_INTERVAL, surface, point, away, prim)[3]
        finally:
            count.copy_(kept)
        self.assertTrue(bool((cut[swept] == BY_PATCH).all()))                                           # (there lie two layers on every line)
        self.assertTrue(torch.equal(fast.by(BY_INTERVAL, surface, point, away, prim)[2], interval[2]))

    def test_the_ways_to_a_section_agree_on_every_hit(self):
        car = carrier()
        fast = mesh_address(car)
        surface, prim, point, away = hits(car, 20000, 7)
        on_mesh = surface > 0
        tables, interval, patch = (fast.by(first, surface, point, away, prim) for first in (BY_TABLES, BY_INTERVAL, BY_PATCH))
        self.assertTrue(bool((patch[3][~on_mesh] == -1).all()))
        for other in (tables, interval):
            same = (other[0] == patch[0]) & (other[1] == patch[1])
            self.assertTrue(bool(same.all()))
            torch.testing.assert_close(other[2], patch[2], rtol=0, atol=1e-11)                          # the tables 5e-14, the interval 6e-16

    def test_a_chart_without_tables_is_swept_a_bounded_number_of_hits_at_a_time_and_is_none_for_other_kernels(self):
        """A mesh with very many triangles a patch has no tables of its sections, and every hit on it sweeps its patch: one launch over four million hits would hold the
        device for seconds. The launches of the module are sized by the pieces of the patches; kernels that address the hits of their own rays leave such a surface to the
        carrier; and a patch with more pieces than SWEEP is left to the charts, by every kernel."""
        whole = carrier()                                                                               # with tables: what the addresses are
        self.assertEqual((mesh_address(whole).untabled, mesh_address(whole).launch), ([], ma.LAUNCH))
        self.assertIs(mesh_address(whole)._tabled, mesh_address(whole)._members["base"])
        sections, made = AtlasChart._sections, []

        def none_for_the_ball(chart):                                                                   # as above SECTION_ENTRIES
            made.append(chart)
            with mock.patch.object(AtlasChart, "SECTION_ENTRIES", 0 if len(made) == 1 else AtlasChart.SECTION_ENTRIES):
                sections(chart)
        with mock.patch.object(AtlasChart, "_sections", none_for_the_ball):
            car = carrier()
        self.assertEqual([chart.x_key is None for chart in made], [True, False, False])
        pieces = int(made[0].p_cnt.max())
        surface, prim, point, away = hits(car, 20000, 7)
        expected, on_ball, on_mesh = whole.address(surface, point, away, prim), surface == 1, surface > 0
        with mock.patch.object(ma, "STEPS", 5000 * pieces):
            fast = mesh_address(car)
        self.assertEqual((fast.untabled, fast.launch), ([1], 5000))
        lanes = []

        class Counting:
            def __getattr__(self, name):
                return lambda n, *given: (lanes.append(n), getattr(program, name)(n, *given))
        program, fast.program = fast.program, Counting()
        try:
            got, answered = car.address(surface, point, away, prim), fast.answered
            way = fast.by(BY_TABLES, surface, point, away, prim)[3]
        finally:
            fast.program = program
        self.assertEqual((max(lanes), sum(lanes)), (5000, 2 * len(surface)))
        self.assertGreater(answered, .999 * int(on_mesh.sum()))
        self.assertTrue(torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1]))
        torch.testing.assert_close(got[2], expected[2], rtol=0, atol=1e-11)
        self.assertEqual(set(way[on_ball].unique().tolist()) - {-1}, {BY_PATCH})
        self.assertNotIn(BY_PATCH, way[on_mesh & ~on_ball].unique().tolist())
        # what another kernel is given: the ball is no surface of it, the others are
        base = fast.given_to(Program(ma.__file__.replace(".py", ".cu"), COMPARED=1))._given["base"]
        self.assertEqual(base[:, BASES.index("HAS")].tolist(), [0, 0, 1, 1])
        self.assertEqual(fast._members["base"][:, BASES.index("HAS")].tolist(), [0, 1, 1, 1])
        # no lane goes through a patch of more than SWEEP pieces: such hits are the charts'
        counts = made[0].p_cnt[(expected[0][on_ball] - car.face_base[car._surface_faces[1][0]]) % made[0].G]
        limit = int(counts.median())
        fast.given.set(sweep=limit)
        try:
            again, left = car.address(surface, point, away, prim), answered - fast.answered
        finally:
            fast.given.set(sweep=ma.SWEEP)
        self.assertEqual(left, int((counts > limit).sum()))
        self.assertGreater(left, 1000)
        self.assertTrue(torch.equal(again[0], expected[0]))
        torch.testing.assert_close(again[2], expected[2], rtol=0, atol=1e-7)

    def test_hits_without_a_triangle_and_carriers_without_meshes_go_the_charts_way(self):
        car = carrier()
        surface, prim, point, away = hits(car, 2000, 5)
        a, b = car.address(surface, point, away), car.address_by_charts(surface, point, away)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        flat = SurfaceCarrier([SurfaceSpec("floor", "rect", FLOOR, .5)], device="cuda")
        self.assertIsNone(mesh_address(flat))
        p = torch.tensor([[.2, .3, 0.]], dtype=torch.float64, device="cuda")
        up = torch.tensor([[0., 0., 1.]], dtype=torch.float64, device="cuda")
        self.assertEqual(int(flat.address(torch.zeros(1, dtype=torch.long, device="cuda"), p, up, torch.zeros(1, dtype=torch.long, device="cuda"))[0]), int(flat.address_by_charts(torch.zeros(1, dtype=torch.long, device="cuda"), p, up)[0]))


if __name__ == "__main__":
    unittest.main()
