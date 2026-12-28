"""Kernels in CUDA C++ compiled at run time (coflo.physical.cuda_kernel), the ones that trace rays (ray_kernel), the shapes they are given
(shapes), and the times of stages on the device (stages)."""
import os
import re
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from coflo.physical import cuda_kernel
from coflo.physical.cuda_kernel import Program, on_host, run_of, upload

HERE = Path(cuda_kernel.__file__).parent
SOURCE = """#include "kernel.cuh"
struct Pair { const float *a, *b; real by; int shift; };
struct Unused { char strange; };
KERNEL scale(unsigned n, float* x, real s) { LANE(n); x[lane] = float(x[lane] * s); }
KERNEL join(unsigned n, Pair p, const bool* on, float* out) { LANE(n); out[lane] = on[lane] ? float(p.a[lane] * p.by + p.b[lane] + p.shift) : -1.f; }
KERNEL count(unsigned n, const int* which, long long* to) { LANE(n); atomicAdd((unsigned long long*)to + which[lane], 1ull); }
KERNEL third(unsigned n, double* x) { LANE(n); x[lane] = double(1_r / 3_r); }
"""


def cuda(*x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype, device="cuda")


@unittest.skipUnless(torch.cuda.is_available(), "kernels run on the GPU")
class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        for name in ("kernel.cuh", "shapes.cuh"):
            shutil.copy(HERE / name, cls.folder)
        cls.kept = mock.patch.dict(os.environ, COFLO_KERNELS=str(cls.folder / "kept"))
        cls.kept.start()
        cls.program = cls.source("some.cu", SOURCE)

    @classmethod
    def tearDownClass(cls):
        cls.kept.stop()
        shutil.rmtree(cls.folder, ignore_errors=True)

    @classmethod
    def source(cls, name, text, **settings):
        (cls.folder / name).write_text(text, encoding="utf8")
        return Program(cls.folder / name, **settings)

    def test_a_launch_does_what_the_source_says_for_every_lane_and_no_other(self):
        x = torch.arange(1000, dtype=torch.float32, device="cuda")
        self.program.scale(300, x, 2)                                           # more lanes than a block has, not a multiple of it
        self.assertEqual(x[:300].tolist(), [2. * k for k in range(300)])
        self.assertEqual(x[300:].tolist(), list(map(float, range(300, 1000))))
        self.program.scale(0, x, 5.)
        self.assertEqual(float(x[1]), 2.)
        to = torch.zeros(3, dtype=torch.int64, device="cuda")
        self.program.count(1000, torch.arange(1000, device="cuda").remainder(3).to(torch.int32), to)
        self.assertEqual(to.tolist(), [334, 333, 333])

    def test_structures_hold_tensors_and_numbers_and_can_be_changed(self):
        pair = self.program.struct("Pair", a=cuda(1, 2, 3), b=cuda(10, 20, 30), by=2., shift=-1)
        out, on = torch.empty(3, device="cuda"), cuda(1, 0, 1, dtype=torch.bool)
        self.program.join(3, pair, on, out)
        self.assertEqual(out.tolist(), [11., -1., 35.])
        self.program.join(3, pair.set(b=cuda(0, 0, 0), shift=0), on, out)
        self.assertEqual(out.tolist(), [2., -1., 6.])

    def test_the_arithmetic_is_of_the_type_that_was_asked_for(self):
        single, double = torch.empty(1, dtype=torch.float64, device="cuda"), torch.empty(1, dtype=torch.float64, device="cuda")
        self.program.third(1, single)
        self.source("some.cu", SOURCE, real="double").third(1, double)
        self.assertEqual(float(double), 1 / 3)
        self.assertEqual(float(single), float(np.float32(1 / 3)))
        with self.assertRaises(ValueError):
            Program(self.folder / "some.cu", real="half")

    def test_what_does_not_fit_the_declaration_is_an_error_in_python(self):
        run, x = self.program, cuda(1, 2, 3)
        for wrong in (x.double(), x.cpu(), torch.ones(4, 2, device="cuda")[:, 0], 5, "x"):
            with self.assertRaises(TypeError):
                run.scale(3, wrong, 1.)
        with self.assertRaises(TypeError):                                       # a number, not a tensor: reading it would wait
            run.scale(3, x, cuda(2.))
        with self.assertRaises(TypeError):
            run.scale(3, x)
        with self.assertRaises(ValueError):
            run.scale(-1, x, 1.)
        with self.assertRaises(ValueError):
            run.struct("Pair", shift=1 << 31)
        with self.assertRaisesRegex(TypeError, "no member c"):
            run.struct("Pair", c=1)
        on, out = cuda(1, dtype=torch.bool), torch.empty(1, device="cuda")
        with self.assertRaisesRegex(TypeError, "b, shift not set"):
            run.join(1, run.struct("Pair", a=x, by=1.), on, out)
        other = self.source("some.cu", SOURCE, real="double").struct("Pair", a=x, b=x, by=1., shift=0)
        with self.assertRaisesRegex(TypeError, "structure Pair of this program"):
            run.join(1, other, on, out)
        run.join(1, run.struct("Pair", a=None, b=None, by=1., shift=0), cuda(0, dtype=torch.bool), out)       # pointers that are not followed
        self.assertEqual(out.tolist(), [-1.])
        with self.assertRaises(AttributeError):
            run.nothing

    def test_a_source_that_is_wrong_tells_where(self):
        broken = self.source("broken.cu", '#include "kernel.cuh"\nKERNEL one(unsigned n, float* x) {\n    LANE(n);\n    x[lane] = nobody;\n}\n')
        with self.assertRaisesRegex(RuntimeError, r"broken\.cu\(4\)[\s\S]*nobody"):
            broken.one(1, cuda(1.))
        with self.assertRaisesRegex(ValueError, "number of lanes"):
            self.source("lanes.cu", '#include "kernel.cuh"\nKERNEL one(int n, float* x) { LANE(n); }\n')
        with self.assertRaisesRegex(ValueError, "short"):
            self.source("type.cu", '#include "kernel.cuh"\nKERNEL one(unsigned n, short* x) { LANE(n); }\n')

    def test_a_compiled_program_is_kept_on_the_disk(self):
        text = SOURCE + "// another text\n"
        self.source("first.cu", text).scale(1, cuda(1.), 1.)
        files = set((self.folder / "kept").iterdir())
        shutil.copy(self.folder / "first.cu", self.folder / "sub.cu")
        again = cuda_kernel._Program(self.folder / "first.cu", "float", {})
        with mock.patch.object(cuda_kernel, "_compile", side_effect=AssertionError("compiled again")):
            x = cuda(3.)
            again.scale(1, x, 2.)
        self.assertEqual(float(x), 6.)
        self.assertEqual(set((self.folder / "kept").iterdir()), files)
        self.assertTrue(all(f.suffix == ".bin" for f in files))

    def test_a_launch_stands_in_order_with_torch_and_runs_from_any_thread(self):
        x = torch.zeros(1 << 20, device="cuda")

        def steps():
            for _ in range(20):
                x.add_(1.)
                self.program.scale(len(x), x, 2.)
        thread = threading.Thread(target=steps)
        thread.start()
        thread.join()
        expected = 0.
        for _ in range(20):
            expected = 2 * (expected + 1)
        self.assertEqual(x.unique().tolist(), [expected])

    def test_numbers_of_the_host_and_lists_that_are_kept_there(self):
        self.assertEqual(upload(np.array([3, 1]), torch.int64).tolist(), [3, 1])
        rows = torch.tensor([4, 5, 6], device="cuda")
        self.assertIs(on_host(rows), on_host(rows))
        self.assertEqual((run_of(rows), run_of(rows.clone() * 2), run_of(rows[:0]), run_of(rows.flip(0))), (4, None, None, None))
        known = len(cuda_kernel._on_host)
        del rows
        self.assertLess(len(cuda_kernel._on_host), known)                       # they go with the tensor

    # ------------------------------------------------------------------------------------------------ rays, shapes
    def test_a_kernel_with_rays_finds_what_a_mesh_stops(self):
        from coflo.physical.ray_kernel import Group, Mesh, ray_kernel
        program = self.source("rays.cu", '#include "shapes.cuh"\nKERNEL stops(unsigned n, const real* x, const real* d, Shapes shapes, bool* hit) {\n    LANE(n);\n'
                                         '    hit[lane] = !passes(shapes.meshes, at(x + 3 * lane), at(d + 3 * lane), 0, 1);\n}\n')
        corner = torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], device="cuda")
        mesh = Mesh(corner[torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], device="cuda")])           # a tetrahedron
        given = program.struct("Shapes", count=1, kind=None, surface=None, into=None, meshes=mesh.handle)
        gen = torch.Generator(device="cuda").manual_seed(1)
        x, y = (3 * torch.rand((5000, 3), device="cuda", generator=gen) - 1 for _ in range(2))
        hit = torch.empty(5000, dtype=torch.bool, device="cuda")
        ray_kernel(program, "stops")(5000, x, (y - x).contiguous(), given, hit)
        a, d = x.double(), (y - x).double()                                     # the part of a segment inside the four half spaces
        near, far = torch.zeros(5000, dtype=torch.float64, device="cuda"), torch.ones(5000, dtype=torch.float64, device="cuda")
        for n, c in ((torch.tensor([-1., 0, 0]), 0.), (torch.tensor([0., -1, 0]), 0.), (torch.tensor([0., 0, -1]), 0.), (torch.tensor([1., 1, 1]), 1.)):
            n = n.double().cuda()
            s, slope = (c - a @ n) / (d @ n), d @ n
            near, far = torch.where(slope < 0, torch.maximum(near, s), near), torch.where(slope > 0, torch.minimum(far, s), far)
        crosses = (near < far) & ((near > 0) | (far < 1))                       # it passes through the surface, not only along inside
        self.assertGreater(int(crosses.sum()), 300)
        self.assertLessEqual(int((hit != crosses).sum()), 2)                    # (a segment that ends on a face)
        with self.assertRaises(TypeError):
            ray_kernel(program, "stops")(5000, x, given, hit)
        self.assertIs(ray_kernel(program, "stops"), ray_kernel(program, "stops"))
        # many meshes at their places are asked by one ray: it stops where one of them would stop it in its own frame
        onto = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        onto[:, :3, 3] = torch.tensor([[.5, 0, 0], [.5, 1, 0], [0, 0, -1.]])
        onto[1, :3, :3] = torch.tensor([[0., -.5, 0], [.5, 0, 0], [0, 0, 1.5]])
        group = Group([mesh] * 3)
        for shift in (0., .25):                                                 # placed twice
            onto[2, 0, 3] = shift
            group.place(onto[:, :3])
            ray_kernel(program, "stops")(5000, x, (y - x).contiguous(), given.set(meshes=group.handle), hit)
            each = []
            for back in torch.linalg.inv(onto).float().cuda():
                one = torch.empty_like(hit)
                ray_kernel(program, "stops")(5000, (x @ back[:3, :3].T + back[:3, 3]).contiguous(), ((y - x) @ back[:3, :3].T).contiguous(), given.set(meshes=mesh.handle), one)
                each.append(one)
            self.assertGreater(min(int(one.sum()) for one in each), 50)
            self.assertLessEqual(int((hit != (each[0] | each[1] | each[2])).sum()), 2)

    def test_a_hit_tells_its_side_and_a_ray_can_ask_one_side_alone(self):
        """Rays through a cube whose triangles go round counterclockwise as seen from outside, and through one that has them the other way round."""
        from coflo.physical.ray_kernel import Mesh, ray_kernel
        program = self.source("sides.cu", '#include "shapes.cuh"\nKERNEL sides(unsigned n, const real* x, const real* d, long long what, int only, float* t, bool* back) {\n    LANE(n);\n'
                                          '    const Hit hit = nearest(what, at(x + 3 * lane), at(d + 3 * lane), 0, 9, 255, unsigned(only));\n    t[lane] = hit.prim < 0 ? -1 : float(hit.t), back[lane] = hit.back;\n}\n')
        corners = torch.tensor([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)], device="cuda")
        faces = torch.tensor([t for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)) for t in ((a, b, c), (a, c, d))], dtype=torch.long, device="cuda")
        x, d = torch.tensor([[-3., .2, .1], [0., .2, .1]], device="cuda"), torch.tensor([[1., 0., 0.]] * 2, device="cuda")                       # from outside, from its middle
        for turned in (False, True):
            mesh = Mesh(corners[faces.flip(1) if turned else faces])
            for only, distances, sides in ((0, (2., 1.), (turned, not turned)), (16, (4. if turned else 2., 1. if turned else -1.), (False, False)), (32, (2. if turned else 4., -1. if turned else 1.), (True, not turned))):
                t, back = torch.empty(2, device="cuda"), torch.empty(2, dtype=torch.bool, device="cuda")
                ray_kernel(program, "sides")(2, x, d, mesh.handle, only, t, back)
                torch.testing.assert_close(t.cpu(), torch.tensor(distances))
                self.assertEqual(back.tolist(), list(sides), (turned, only))

    def test_no_ray_asks_for_a_record_that_the_pipeline_does_not_have(self):
        """A pipeline has one record of the hit program; a mesh of several parts would have a ray step to the records after it, were its step not 0. The rays of ``passes``
        run no hit program, so that nothing showed where they stepped on (WL150B, review)."""
        from coflo.physical.ray_kernel import Mesh, _trace, ray_kernel
        for hits in (False, True):
            asked = re.findall(r'"r"\((?:255|kinds)\), "r"\((\d+)(?: \| only)?\), "r"\((\d+)\), "r"\((\d+)\), "r"\((\d+)\)', _trace(hits))  # after the kinds: flags, the first record, the step, the miss program
            self.assertEqual(len(asked), 1 + hits)
            for flags, first, step, miss in asked:
                self.assertEqual((first, step, miss), ("0", "0", "0"))
        program = self.source("parts.cu", '#include "shapes.cuh"\nKERNEL ways(unsigned n, const real* x, const real* d, long long what, bool* free) {\n    LANE(n);\n'
                                          '    free[lane] = passes(what, at(x + 3 * lane), at(d + 3 * lane), 0, 1);\n}\n')
        corner, face = torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0]], device="cuda"), torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
        row = Mesh(parts=[((corner + torch.tensor([2. * k, 0, 0], device="cuda")).contiguous(), face, k) for k in range(12)])             # twelve triangles in a row, a part each
        x = torch.tensor([[k + .25, .25, -.5] for k in range(24)], device="cuda")
        free = torch.empty(24, dtype=torch.bool, device="cuda")
        self.assertEqual(ray_kernel(program, "ways").table.f7, 1)                          # its records of the hit program
        ray_kernel(program, "ways")(24, x, cuda([0., 0., 1.]).expand(24, 3).contiguous(), row.handle, free)
        self.assertEqual(free.tolist(), [False, True] * 12)

    def test_a_ray_can_ask_the_meshes_of_one_kind(self):
        """Three meshes in a row, one behind the other along the ray, of the kinds 1, 2 and 4: which of them is in the way of a ray that asks some kinds alone."""
        from coflo.physical.ray_kernel import Group, Mesh, ray_kernel
        program = self.source("kinds.cu", '#include "shapes.cuh"\nKERNEL ways(unsigned n, const real* x, const int* kinds, long long what, bool* free) {\n    LANE(n);\n'
                                          '    free[lane] = passes(what, at(x + 3 * lane), vec{0, 0, 1}, 0, 10, kinds[lane]);\n}\n')
        one = Mesh(torch.tensor([[[-1., -1, 0], [1, -1, 0], [0, 1, 0]]], device="cuda"))
        group = Group([one, one, one])
        place = lambda z, x=0.: [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, z]]
        x, kinds = torch.zeros((8, 3), device="cuda"), torch.arange(8, dtype=torch.int32, device="cuda")
        free = torch.empty(8, dtype=torch.bool, device="cuda")
        for places, stops in (((1., 2., 3.), 7), ((1., -2., 3.), 5), ((-1., -2., -3.), 0)):                         # the meshes in the way of the ray, as bits
            group.place([place(z) for z in places], [1, 2, 4])
            ray_kernel(program, "ways")(8, x, kinds, group.handle, free)
            self.assertEqual(free.tolist(), [not k & stops for k in range(8)])
        group.place([place(z) for z in (1., 2., 3.)])                                                               # no kinds: every ray that asks any asks all
        ray_kernel(program, "ways")(8, x, kinds, group.handle, free)
        self.assertEqual(free.tolist(), [True] + [False] * 7)

    def test_a_kernel_with_rays_finds_the_first_triangle_on_its_way(self):
        from coflo.physical.ray_kernel import Group, Mesh, ray_kernel, wants_hits
        program = self.source("nearest.cu", '#include "shapes.cuh"\nKERNEL first(unsigned n, const real* x, const real* d, long long what, float* t, int* which, float* weights, bool* free) {\n    LANE(n);\n'
                                          '    const Hit hit = nearest(what, at(x + 3 * lane), at(d + 3 * lane), 0, 1);\n'
                                          '    t[lane] = float(hit.t), which[2 * lane] = hit.instance, which[2 * lane + 1] = hit.prim, weights[2 * lane] = float(hit.u), weights[2 * lane + 1] = float(hit.v);\n'
                                          '    free[lane] = passes(what, at(x + 3 * lane), at(d + 3 * lane), 0, 1);\n}\n')
        self.assertTrue(wants_hits(program))
        self.assertFalse(wants_hits(self.source("passes_only.cu", '#include "shapes.cuh"\nKERNEL stops(unsigned n, const real* x, const real* d, Shapes shapes, bool* hit) {\n    LANE(n);\n'
                                                           '    hit[lane] = !passes(shapes.meshes, at(x + 3 * lane), at(d + 3 * lane), 0, 1);       // not the nearest( one\n}\n')))
        corner = torch.tensor([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], device="cuda")
        faces = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=torch.int32, device="cuda")
        n = 5000
        gen = torch.Generator(device="cuda").manual_seed(2)
        x, y = (3 * torch.rand((n, 3), device="cuda", generator=gen) - 1 for _ in range(2))
        d = (y - x).contiguous()

        def expected(triangles):
            """(distance, triangle, weights) of the first of these triangles [T, 3, 3] on every segment, in double (Moeller and Trumbore); triangle -1: none."""
            o, w, p = x.double()[:, None], d.double()[:, None], triangles.double()[None]
            e1, e2 = p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0]
            h = torch.linalg.cross(w.expand(-1, e2.shape[1], -1), e2.expand(n, -1, -1))
            det = (e1 * h).sum(-1)
            s = o - p[:, :, 0]
            u = (s * h).sum(-1) / det
            q = torch.linalg.cross(s, e1.expand(n, -1, -1))
            v = (w * q).sum(-1) / det
            t = (e2 * q).sum(-1) / det
            ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
            t = torch.where(ok, t, torch.full_like(t, 2.))
            best = t.argmin(1)
            row = torch.arange(n, device="cuda")
            return t[row, best], torch.where(t[row, best] < 2, best, -1), torch.stack((u[row, best], v[row, best]), 1), t.sort(1).values

        def asked(handle):
            t, which, weights, free = torch.empty(n, device="cuda"), torch.empty((n, 2), dtype=torch.int32, device="cuda"), torch.empty((n, 2), device="cuda"), torch.empty(n, dtype=torch.bool, device="cuda")
            ray_kernel(program, "first")(n, x, d, handle, t, which, weights, free)
            return t.double(), which, weights.double(), free

        def compare(got, triangles, instance, first=None):
            t, which, weights, free = got
            at, prim, uv, ordered = expected(triangles)
            sure = (ordered[:, 1] - ordered[:, 0] > 1e-4) | (prim < 0)                      # (not at an edge that two triangles share, where either may answer)
            self.assertGreater(int((sure & (prim >= 0)).sum()), 300)
            wrong = sure & (which[:, 1] != (prim if first is None else torch.where(prim >= 0, first[prim.clamp_min(0)], -1)))
            self.assertLessEqual(int(wrong.sum()), 2)                                       # (a segment that ends on a face)
            same = sure & ~wrong & (prim >= 0)
            torch.testing.assert_close(t[same], at[same], rtol=0, atol=1e-5)                # measured 5e-7
            torch.testing.assert_close(weights[same], uv[same], rtol=0, atol=1e-5)          # measured 1e-6
            if instance is not None:
                self.assertTrue(bool((which[:, 0][same] == instance[prim[same]]).all()))
            self.assertTrue(bool((t[sure & (prim < 0)] == 1).all()))                        # nothing on the way: the end of the segment
            self.assertLessEqual(int((sure & (free != (prim < 0))).sum()), 2)               # passes() in the same source
            return same

        mesh = Mesh(corner[faces.long()])
        same = compare(asked(mesh.handle), corner[faces.long()], None)
        self.assertTrue(bool((asked(mesh.handle)[1][:, 0][same] == -1).all()))              # a mesh by itself has no number
        # triangles as they lie in a scene's buffers: two parts of one mesh, each with its vertices and the number of its first triangle
        other = (corner * .5 + torch.tensor([1.2, .2, .1], device="cuda")).contiguous()
        joined = Mesh(parts=[(corner, faces[:3].contiguous(), 10), (other, faces, 20)])
        triangles = torch.cat((corner[faces[:3].long()], other[faces.long()]))
        compare(asked(joined.handle), triangles, None, first=torch.tensor([10, 11, 12, 20, 21, 22, 23], dtype=torch.int32, device="cuda"))
        with self.assertRaises(TypeError):
            Mesh(parts=[(corner.double(), faces, 0)])
        # meshes at their places: the hit names the mesh by its number in the group
        onto = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        onto[:, :3, 3] = torch.tensor([[.5, 0, 0], [.5, 1, 0], [0, 0, -1.]])
        onto[1, :3, :3] = torch.tensor([[0., -.5, 0], [.5, 0, 0], [0, 0, 1.5]])
        group = Group([mesh, joined, mesh])
        group.place(onto[:, :3])
        placed = [torch.cat((c, torch.ones_like(c[..., :1])), -1).double() @ m[:3].T.cuda() for c, m in zip((corner[faces.long()], triangles, corner[faces.long()]), onto)]
        compare(asked(group.handle), torch.cat(placed), torch.tensor([0] * 4 + [1] * 7 + [2] * 4, device="cuda"),
                first=torch.tensor([0, 1, 2, 3, 10, 11, 12, 20, 21, 22, 23, 0, 1, 2, 3], dtype=torch.int32, device="cuda"))

    def test_shapes_follow_the_poses_and_tell_what_has_moved(self):
        from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
        from coflo.physical.shapes import Shapes
        program = self.source("shapes.cu", '#include "shapes.cuh"\nKERNEL onto(unsigned n, const real* x, Shapes shapes, real* out) {\n    LANE(n);\n'
                                           '    const vec y = carry(shapes.into + 12 * lane, at(x)); out[3 * lane] = y.x, out[3 * lane + 1] = y.y, out[3 * lane + 2] = y.z;\n}\n'
                                           'KERNEL moved(unsigned n, Moves m) { LANE(n); }\n')

        def pose(x, size=.2, turn=0.):
            m = np.diag([size, size, size, 1.])
            c, s = np.cos(turn), np.sin(turn)
            m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) * size
            m[:3, 3] = x
            return m
        flat = lambda m: tuple(np.asarray(m).reshape(-1).tolist())
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", flat(np.eye(4)), .5), SurfaceSpec("ball", "sphere", flat(pose([0, 0, .3])), .2),
                              SurfaceSpec("block", "box", flat(pose([.5, 0, .3])), .2)], device="cuda")
        shapes = Shapes(program, car, [("sphere", 1), ("box", 2), ("rect", -1)], [np.linalg.inv(pose([0, 0, 1]))])

        def onto(x):
            out = torch.empty((3, 3), device="cuda")
            program.onto(3, cuda(*x), shapes.given, out)
            return out.cpu().numpy()
        self.assertIsNone(shapes.follow())
        np.testing.assert_allclose(onto([.2, 0, .3]), [[1, 0, 0], [-1.5, 0, 0], [1, 0, -3.5]], atol=1e-5)
        self.assertFalse(shapes.follow())                                       # nothing has moved
        step = pose([.1, 0, 0], 1., .5)                                          # both objects by one motion: one body
        for name in ("ball", "block"):
            car.set_pose(name, torch.as_tensor(step) @ car.world[car.index[name]][0])
        before = shapes.into.clone()
        moves = shapes.follow()
        self.assertEqual((moves.bodies, moves.by), ([0, 1, 1], [1, 1, 0]))
        x = np.array([.3, .1, .4])
        carried = (step @ np.array([*x, 1.]))[:3]
        np.testing.assert_allclose(onto(carried)[:2], np.einsum("bij,j->bi", before.numpy()[:2], [*x, 1.]), atol=1e-5)
        old = moves.given._given["before"].cpu().numpy().reshape(2, 3, 3, 4)     # the shapes as they stood to the bodies
        np.testing.assert_allclose(old[1] @ [*carried, 1.], before.numpy() @ [*x, 1.], atol=1e-5)
        np.testing.assert_allclose(old[0], before.numpy(), atol=1e-6)
        car.set_pose("ball", torch.as_tensor(pose([-.5, 0, .3])))
        shapes.place(0, np.linalg.inv(pose([0, 0, 1.2])))
        moves = shapes.follow()
        self.assertEqual((moves.bodies, moves.by), ([0, 1, 0], [1, 0, -1]))

    def test_stages_add_up_to_the_time_of_the_whole_and_keep_their_order(self):
        from coflo.physical.stages import Stages
        x = torch.rand((3000, 3000), device="cuda")
        whole = Stages()
        inner = Stages()
        for name in ("first", "second", "first"):
            x = torch.tanh(x @ x)
            inner.lap(name)
        with whole("alone"):
            x = x + 1
        whole.lap("all")
        whole.take(inner, "of_")
        whole.told("elsewhere", .25)
        self.assertEqual(list(whole), ["alone", "all", "of_first", "of_second", "elsewhere"])
        self.assertEqual(len(whole), 5)
        self.assertEqual(whole["elsewhere"], .25)
        self.assertTrue(all(v >= 0 for v in whole.values()))
        self.assertGreater(whole["of_first"], whole["of_second"])
        self.assertAlmostEqual(whole["all"], whole["of_first"] + whole["of_second"] + whole["alone"], delta=.05 * whole["all"] + 1e-3)


if __name__ == "__main__":
    unittest.main()
