"""The address of hits in single precision (coflo.geometry.hit_address) against the charts' own arithmetic (coflo.geometry.mesh_address), on the small scene of meshes of tests.test_coflo_scene_kernel: smooth and
flat meshes, a floor with two sides, a rectangle; at the first poses and after an edit; and on charts whose triangles are split and whose pieces lie over each other."""
import gc
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry import hit_address as ha                            # noqa: E402
from coflo.geometry.mesh_address import mesh_address                    # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec         # noqa: E402
from coflo.physical.scene_kernel import KernelScene                     # noqa: E402
from tests.test_coflo_mesh_address import FLOOR, winding                # noqa: E402
from tests.test_coflo_mesh_carrier import cube, rigid, sheet, uv_sphere # noqa: E402
from tests.test_coflo_scene_kernel import made                          # noqa: E402

DT = torch.float64


def places(scene, car, each, seed):
    """Random places on every triangle of the shapes that are surfaces of the carrier: (surface, triangle of the surface, triangle of the scene, weights of its second and third corner, the point, a direction away
    from either side)."""
    gen, parts, out = np.random.default_rng(seed), scene.parts, []
    x, faces = (v.cpu().numpy().astype(kind) for v, kind in ((parts.positions, np.float64), (parts.members["face"], np.int64)))
    for shape, name in enumerate(scene.shape_ids):
        i = car.index.get(name, -1)
        if i < 0:
            continue
        spec, first, last = car.specs[i], int(parts.first_face[shape]), int(parts.first_face[shape + 1])
        prim = np.repeat(np.arange(first, last), each if last - first > 2 else 40 * each)
        w = gen.dirichlet((1., 1., 1.), len(prim)).astype(np.float32).astype(np.float64)
        c, pose = x[faces[prim]], np.asarray(scene._poses[shape])
        point = c[:, 0] + w[:, 1:2] * (c[:, 1] - c[:, 0]) + w[:, 2:] * (c[:, 2] - c[:, 0])
        normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        side = np.where(gen.random(len(prim)) < .5, 1., -1.)[:, None] if getattr(spec, "two_sided", False) else 1.
        away = side * normal + .6 * gen.normal(size=(len(prim), 3))
        away = np.where((away * normal).sum(1, keepdims=True) * side > .1, away, side * normal + .1 * gen.normal(size=(len(prim), 3)))
        away /= np.linalg.norm(away, axis=1, keepdims=True)
        own = np.zeros_like(prim) if spec.kind == "rect" else prim - first
        out.append((np.full(len(prim), i), own, prim, w[:, 1:], point @ pose[:, :3].T + pose[:, 3], away @ pose[:, :3].T))
    kinds = (torch.long, torch.long, torch.long, DT, DT, DT)
    return [torch.as_tensor(np.concatenate(a), dtype=k, device="cuda") for a, k in zip(zip(*out), kinds)]


def loaded(car):
    """What HitAddress and its kernel ask of a KernelScene, for a carrier without an adapter: its shapes where they were loaded."""
    positions, faces, normals, first_face, first_vertex = [], [], [], [0], [0]
    for spec in car.specs:
        V, F = (np.array(ha.SQUARE[0]), np.array(ha.SQUARE[1])) if spec.kind == "rect" else (np.asarray(spec.mesh.vertices, np.float64), np.asarray(spec.mesh.faces, np.int64))
        m = np.array(spec.to_world, np.float64).reshape(4, 4)
        positions.append(V @ m[:3, :3].T + m[:3, 3]), faces.append(F + first_vertex[-1])
        first_face.append(first_face[-1] + len(F)), first_vertex.append(first_vertex[-1] + len(V))
    cuda = lambda x, kind: torch.as_tensor(np.concatenate(x), dtype=kind, device="cuda").contiguous()
    owner = [np.full((b - a, 1), k) for k, (a, b) in enumerate(zip(first_face, first_face[1:]))]
    parts = SimpleNamespace(positions=cuda(positions, torch.float64), first_face=np.array(first_face), members=dict(face=cuda(faces, torch.int32), owner=cuda(owner, torch.int32)))
    n = len(car.specs)
    return SimpleNamespace(parts=parts, shape_ids=[s.shape_id for s in car.specs], pose=torch.eye(4, device="cuda")[:3].repeat(n, 1, 1).contiguous(), _poses=np.tile(np.eye(4)[:3], (n, 1, 1)), follow=lambda: None)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class HitAddressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.mitsuba, cls.adapter, cls.carrier = made(cls.folder)
        cls.scene = KernelScene(cls.adapter, cls.carrier)

    @classmethod
    def tearDownClass(cls):
        cls.mitsuba = cls.adapter = cls.carrier = cls.scene = None
        gc.collect()
        dr.sync_thread()
        shutil.rmtree(cls.folder, ignore_errors=True)

    def compare(self, scene, car, each, seed, answered=1., near=2e-4):
        """The two addresses of random places. answered: the least share that the tables answer; near: how far u and v may be apart."""
        scene.follow()
        surface, prim, triangle, w, point, away = places(scene, car, each, seed)
        patch, bins, q, done = ha.met(scene, car, triangle, w, away)
        patch_c, bins_c, q_c, _ = mesh_address(car)(surface, point, away, prim)
        n = len(patch)
        self.assertGreaterEqual(int(done.sum()), answered * n)
        there = done & (patch == patch_c)
        self.assertLess(int((done & ~there).sum()), 1e-3 * n + 1)                                       # (a point on the line between two patches)
        off = (q - q_c)[there].abs()
        self.assertLess(float(off[:, 0].max()), near)
        self.assertLess(float(off[:, 1].max()), near)
        same = there & (bins == bins_c)
        self.assertLess(int((there & ~same).sum()), 1e-3 * n + 1)                                       # (a direction on the border of two bins)
        self.assertLess(float((q - q_c)[same][:, 2:].abs().max()), 2e-3)                                # (near the normal a small turn is a large one in azimuth)
        return dict(n=n, answered=int(done.sum()) / n, largest=off.amax(0).tolist(), surfaces=len(surface[done].unique()))

    def test_the_addresses_are_the_charts_own(self):
        car = self.carrier
        for step in (None, ("ball", .7, (.2, .3, .1)), ("wall", -.4, (.1, 0., .2))):                     # at the first poses, and after an edit of a mesh and of the rectangle
            if step is not None:
                name, angle, t = step
                car.set_pose(name, np.array(rigid(angle, t)) @ np.array(car.specs[car.index[name]].to_world))
            got = self.compare(self.scene, car, 60, 3)
            print(step, got)
            self.assertEqual(got["surfaces"], len(car.specs))
        self.assertEqual(len(ha.hit_address(self.scene, car).surfaces), len(car.specs))

    def test_split_triangles_and_pieces_that_lie_over_each_other(self):
        """A sphere cut into charts, a bowl with a back side, a cube, a ramp that winds more than once around (its two ends lie over each other in the chart: these spans are left to the general way)."""
        bowl = sheet(10, 10, 1., 1., lambda x, y: .9 * ((x - .5) ** 2 + (y - .47) ** 2))
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", FLOOR, .5), SurfaceSpec("ball", "mesh", rigid(.3, (.1, 0., .9)), .3, uv_sphere(.35), partition="atlas"),
                              SurfaceSpec("bowl", "mesh", rigid(-.2, (-.6, -.5, .31)), .3, bowl, True, partition="atlas"), SurfaceSpec("cube", "mesh", rigid(1.1, (.5, .4, .3)), .2, cube(.2), partition="atlas"),
                              SurfaceSpec("winding", "mesh", rigid(.4, (.1, .2, .3)), 2.5, winding(), True, partition="atlas")], device="cuda")
        got = self.compare(loaded(car), car, 60, 5, answered=.97, near=1e-3)                            # 2.8e-4, where a line of the ramp's one patch is short
        split = [int((car._charts[i][0].s_cnt > 1).sum()) for i in (1, 2, 3, 4)]
        print(got, "triangles split:", split)
        self.assertGreater(sum(split), 0)
        self.assertLess(got["answered"], 1.)


if __name__ == "__main__":
    unittest.main()
