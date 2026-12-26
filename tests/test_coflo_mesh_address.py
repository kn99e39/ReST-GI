"""The address of hits on mesh surfaces by a kernel (coflo.geometry.mesh_address) against the charts' own (SurfaceCarrier.address_by_charts)."""
import math
import unittest

import numpy as np
import torch

from coflo.geometry.mesh_address import mesh_address
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from tests.test_coflo_mesh_carrier import cube, rigid, sheet, uv_sphere

FLOOR = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def carrier():
    """A rectangle and three meshes: a smooth closed sphere, a bowl with a back side, a cube of flat faces."""
    bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))
    return SurfaceCarrier([SurfaceSpec("floor", "rect", FLOOR, .5), SurfaceSpec("ball", "mesh", rigid(.3, (.1, 0., .9)), .3, uv_sphere(.35)),
                           SurfaceSpec("bowl", "mesh", rigid(-.2, (-.6, -.5, .31)), .3, bowl, True), SurfaceSpec("cube", "mesh", rigid(1.1, (.5, .4, .3)), .2, cube(.2))], device="cuda")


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
